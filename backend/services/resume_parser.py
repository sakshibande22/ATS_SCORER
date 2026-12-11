
import io
import os
import magic
import shutil
import subprocess
import tempfile
import zipfile

from typing import Tuple, Optional

import pdfplumber
from docx import Document
import PyPDF2

from backend.utils.file_utils import (
    FileParsingError,
    TextExtractionError,
    FileUploadError,
    log_error,
    log_warning,
    log_info,
    with_fallback
)

from backend.core.config import (
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB
)


class FileValidationError(Exception):
    pass


# --------------------------------------------------
# FILE VALIDATION
# --------------------------------------------------

def validate_file(
    file_data: bytes,
    filename: str
) -> Tuple[bool, str, Optional[str]]:

    file_size_bytes = len(file_data)

    if file_size_bytes > MAX_FILE_SIZE_BYTES:
        size_mb = file_size_bytes / (1024 * 1024)

        return False, (
            f"File size ({size_mb:.2f} MB) exceeds the "
            f"maximum of {MAX_FILE_SIZE_MB} MB."
        ), None

    if file_size_bytes == 0:
        return False, "Uploaded file is empty.", None

    extension = os.path.splitext(filename)[1].lower()

    extension_map = {
        ".pdf": "pdf",
        ".docx": "docx",
        ".doc": "doc"
    }

    if extension not in extension_map:
        return False, "Please upload a PDF, DOC, or DOCX file.", None

    file_type = extension_map[extension]

    # Validate actual file signatures and structure
    try:
        if file_type == "pdf":
            if not file_data.startswith(b"%PDF-"):
                return False, "Invalid PDF file content.", None

        elif file_type == "docx":
            if not zipfile.is_zipfile(io.BytesIO(file_data)):
                return False, "Invalid DOCX file content.", None

            with zipfile.ZipFile(io.BytesIO(file_data)) as archive:
                required_files = {
                    "[Content_Types].xml",
                    "word/document.xml"
                }

                if not required_files.issubset(set(archive.namelist())):
                    return False, "Invalid or corrupted DOCX document.", None

        elif file_type == "doc":
            ole_signature = bytes.fromhex(
                "D0CF11E0A1B11AE1"
            )

            if not file_data.startswith(ole_signature):
                return False, "Invalid legacy DOC file content.", None

        mime_type = magic.from_buffer(file_data, mime=True)

        log_info(
            f"Detected MIME type: {mime_type}, file type: {file_type}",
            context="resume_parser"
        )

    except FileValidationError:
        raise

    except Exception as e:
        log_error(e, context="validate_file")
        return False, f"Could not validate file: {e}", None

    return True, "", file_type


# --------------------------------------------------
# PDF HYPERLINK EXTRACTION
# --------------------------------------------------

def _extract_pdf_hyperlinks(file_data: bytes) -> str:

    urls = []

    try:
        reader = PyPDF2.PdfReader(io.BytesIO(file_data))

        for page in reader.pages:

            if "/Annots" not in page:
                continue

            for annot_ref in page["/Annots"]:

                try:
                    annot = annot_ref.get_object()

                    if annot.get("/Subtype") != "/Link":
                        continue

                    action = annot.get("/A", {})
                    uri = action.get("/URI", "")

                    if isinstance(uri, bytes):
                        uri = uri.decode("utf-8", errors="ignore")

                    if isinstance(uri, str):
                        uri = uri.strip()

                        if uri.startswith("http"):
                            urls.append(uri)

                except Exception:
                    pass

    except Exception:
        pass

    return "\n".join(urls)


# --------------------------------------------------
# PDF EXTRACTION
# --------------------------------------------------

def _extract_pdf_with_pdfplumber(file_data: bytes) -> str:

    text = ""

    with pdfplumber.open(io.BytesIO(file_data)) as pdf:

        for page in pdf.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

    if not text.strip():
        raise TextExtractionError(
            "pdfplumber extracted no text",
            user_message="No text could be extracted from the PDF."
        )

    hyperlinks = _extract_pdf_hyperlinks(file_data)

    if hyperlinks:
        text = text.strip() + "\n" + hyperlinks

    return text.strip()


def _extract_pdf_with_pypdf2(file_data: bytes) -> str:

    text = ""

    reader = PyPDF2.PdfReader(io.BytesIO(file_data))

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    if not text.strip():
        raise TextExtractionError(
            "PyPDF2 extracted no text",
            user_message="No text could be extracted from the PDF."
        )

    hyperlinks = _extract_pdf_hyperlinks(file_data)

    if hyperlinks:
        text = text.strip() + "\n" + hyperlinks

    return text.strip()


def extract_text_from_pdf(file_data: bytes) -> str:

    try:

        result, used_fallback = with_fallback(
            _extract_pdf_with_pdfplumber,
            _extract_pdf_with_pypdf2,
            file_data,
            log_fallback=True
        )

        if used_fallback:
            log_info(
                "PDF extraction succeeded using PyPDF2 fallback",
                context="resume_parser"
            )

        return result

    except Exception as e:

        log_error(e, context="extract_text_from_pdf")

        raise FileParsingError(
            "Failed to extract text from PDF using both pdfplumber "
            "and PyPDF2. The PDF may be corrupted, password-protected, "
            "or contain only scanned images."
        ) from e


# --------------------------------------------------
# DOCX EXTRACTION
# --------------------------------------------------

def extract_text_from_docx(file_data: bytes) -> str:

    try:

        doc = Document(io.BytesIO(file_data))
        text_parts = []

        for paragraph in doc.paragraphs:

            if paragraph.text.strip():
                text_parts.append(paragraph.text)

        for table in doc.tables:

            for row in table.rows:

                for cell in row.cells:

                    if cell.text.strip():
                        text_parts.append(cell.text)

        text = "\n".join(text_parts)

        if not text.strip():
            raise FileParsingError(
                "No text could be extracted from the DOCX document."
            )

        # Extract hyperlinks
        try:

            for rel in doc.part.rels.values():

                if "hyperlink" in rel.reltype.lower():

                    url = rel._target

                    if isinstance(url, str) and url.startswith("http"):
                        text += "\n" + url

        except Exception:
            pass

        log_info(
            f"Extracted {len(text)} characters from DOCX",
            context="resume_parser"
        )

        return text.strip()

    except FileParsingError:
        raise

    except Exception as e:

        log_error(e, context="extract_text_from_docx")

        raise FileParsingError(
            "Failed to extract text from DOCX. "
            "The document may be corrupted or unsupported."
        ) from e


# --------------------------------------------------
# LEGACY DOC EXTRACTION
# --------------------------------------------------

def extract_text_from_doc(file_data: bytes) -> str:

    antiword_path = shutil.which("antiword")

    if not antiword_path:
        raise FileParsingError(
            "Legacy DOC extraction requires Antiword. "
            "Install the Antiword executable and add it to PATH, "
            "then restart your backend."
        )

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            suffix=".doc",
            delete=False
        ) as temp_file:

            temp_file.write(file_data)
            temp_path = temp_file.name

        result = subprocess.run(
            [antiword_path, temp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False
        )

        if result.returncode != 0:
            raise FileParsingError(
                "Antiword could not read this DOC document. "
                "The file may be corrupted or password-protected."
            )

        text = result.stdout.strip()

        if not text:
            raise FileParsingError(
                "No text could be extracted from the DOC document."
            )

        log_info(
            f"Extracted {len(text)} characters from DOC",
            context="resume_parser"
        )

        return text

    except FileParsingError:
        raise

    except subprocess.TimeoutExpired as e:

        raise FileParsingError(
            "DOC extraction timed out."
        ) from e

    except Exception as e:

        log_error(e, context="extract_text_from_doc")

        raise FileParsingError(
            f"Failed to extract text from DOC: {e}"
        ) from e

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# --------------------------------------------------
# GENERAL TEXT EXTRACTION
# --------------------------------------------------

def extract_text(file_data: bytes, file_type: str) -> str:

    if file_type == "pdf":
        return extract_text_from_pdf(file_data)

    elif file_type == "docx":
        return extract_text_from_docx(file_data)

    elif file_type == "doc":
        return extract_text_from_doc(file_data)

    else:
        raise FileValidationError(
            f"Invalid file type: {file_type}. "
            "Supported types are PDF, DOCX, and DOC."
        )


# --------------------------------------------------
# MAIN RESUME PARSER
# --------------------------------------------------

def parse_resume_file(
    file_data: bytes,
    filename: str
) -> Tuple[str, dict]:

    log_info(
        f"Parsing file: {filename}",
        context="parse_resume_file"
    )

    # Phase 1: Validation
    try:

        is_valid, error_msg, file_type = validate_file(
            file_data,
            filename
        )

        if not is_valid:

            log_warning(
                f"Validation failed for {filename}",
                context="parse_resume_file"
            )

            raise FileValidationError(error_msg)

    except FileValidationError:
        raise

    except Exception as e:

        log_error(e, context="parse_resume_file_validation")

        raise FileValidationError(
            "Could not validate the uploaded file."
        ) from e

    # Phase 2: Text extraction
    try:

        text = extract_text(file_data, file_type)

        log_info(
            f"Extracted {len(text)} characters from {filename}",
            context="parse_resume_file"
        )

    except FileParsingError:
        raise

    except Exception as e:

        log_error(e, context="parse_resume_file_extraction")

        raise FileParsingError(
            "An unexpected error occurred while processing "
            "the resume. Please try again."
        ) from e

    # Phase 3: Metadata
    metadata = {
        "filename": filename,
        "file_type": file_type,
        "file_size_bytes": len(file_data),
        "text_length": len(text),
        "success": True
    }

    return text, metadata
