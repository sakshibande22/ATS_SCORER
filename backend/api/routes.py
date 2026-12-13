
import logging
from typing import List

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import Response

from backend.api.auth import get_current_user
from backend.models.schemas import (
    AnalysisResponse,
    ComponentScores,
    JDComparison,
    SkillValidationDetails,
)

logger = logging.getLogger("ats_resume_scorer")

router = APIRouter(prefix="/api/v1", tags=["Analysis"])


@router.post("/analyze-resume", response_model=AnalysisResponse)
async def analyze_resume(
    request: Request,
    resume: UploadFile = File(
        ...,
        description="Resume file — PDF or DOCX, max 5 MB",
    ),
    job_description: str = Form(
        "",
        description="Job description text (optional)",
    ),
    user_id: str = Depends(get_current_user),
):
    warnings: List[str] = []

    # Parse uploaded resume.
    try:
        file_bytes = await resume.read()

        if not file_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded resume is empty.",
            )

        if len(file_bytes) > 5 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Resume file exceeds the 5 MB limit.",
            )

        filename = resume.filename or "resume"

        from backend.services.resume_parser import parse_resume_file

        resume_text, _metadata = parse_resume_file(
            file_bytes,
            filename,
        )

        if not resume_text or not resume_text.strip():
            raise HTTPException(
                status_code=422,
                detail="No readable text was found in the uploaded resume.",
            )

        logger.info(
            "Parsed '%s': %s characters extracted",
            filename,
            len(resume_text),
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("File parsing failed")

        raise HTTPException(
            status_code=422,
            detail=f"Could not read or parse the resume: {exc}",
        )

    finally:
        await resume.close()

    # Run analysis without loading local spaCy or SentenceTransformer models.
    try:
        from backend.services.resume_analyzer import analyze_full_resume

        result = analyze_full_resume(
            resume_text=resume_text,
            nlp=None,
            embedder=None,
            job_description=job_description,
        )

    except Exception as exc:
        logger.exception("Full analysis pipeline failed")

        raise HTTPException(
            status_code=500,
            detail=f"Analysis pipeline failed: {exc}",
        )

    # Extract JD comparison details.
    jd_comparison_result = None
    jd_raw = result.get("jd_comparison")

    if jd_raw:
        jd_comparison_result = JDComparison(
            match_percentage=round(
                float(jd_raw.get("match_percentage", 0.0)),
                1,
            ),
            semantic_similarity=round(
                float(jd_raw.get("semantic_similarity", 0.0)),
                3,
            ),
            matched_keywords=jd_raw.get("matched_keywords", [])[:20],
            missing_keywords=jd_raw.get("missing_keywords", [])[:15],
            skills_gap=jd_raw.get("skills_gap", [])[:10],
        )

    # Extract detailed feedback.
    detailed_fb = result.get("detailed_feedback", [])

    # Extract skill validation details.
    svd_raw = result.get("skill_validation_details") or {}

    skill_val_details = SkillValidationDetails(
        validated=svd_raw.get("validated", []),
        unvalidated=svd_raw.get("unvalidated", []),
        total=svd_raw.get("total", 0),
        validated_count=svd_raw.get("validated_count", 0),
        validation_pct=svd_raw.get("validation_pct", 0.0),
    )

    # Construct API response.
    try:
        response = AnalysisResponse(
            ats_score=result["ats_score"],
            ATS_score=result["ats_score"],
            component_scores=ComponentScores(
                **result["component_scores"]
            ),
            issues_summary=result["issues_summary"],
            detailed_feedback=detailed_fb,
            jd_match_analysis=jd_comparison_result,
            skill_validation_details=skill_val_details,

            # Retro-compatibility fields.
            keyword_match=(
                jd_comparison_result.match_percentage
                if jd_comparison_result
                else 0.0
            ),
            missing_keywords=result.get("missing_keywords", []),
            matched_keywords=result.get("matched_keywords", []),
            skills=list(result.get("skills", [])[:20]),
            jd_comparison=jd_comparison_result,
            interpretation=result.get("interpretation", ""),
        )

    except Exception as exc:
        logger.exception("API response construction failed")

        raise HTTPException(
            status_code=500,
            detail=f"Could not construct analysis response: {exc}",
        )

    # Save analysis history (non-blocking).
    try:
        from backend.database.supabase_db import save_analysis

        await save_analysis(
            user_id,
            filename,
            result,
        )

    except Exception as exc:
        logger.warning(
            "History save failed (non-blocking): %s",
            exc,
        )

    return response


@router.get("/health")
async def health_check(request: Request):
    """Check API status without loading heavy NLP models."""

    return {
        "status": "healthy",
        "nlp_loaded": False,
        "embedder_loaded": False,
        "models_loaded": False,
        "analysis_mode": "lightweight",
    }


@router.get("/history")
async def get_history(
    user_id: str = Depends(get_current_user),
):
    """Return the signed-in user's past analyses."""

    from backend.database.supabase_db import get_user_history

    try:
        return await get_user_history(user_id)

    except Exception as exc:
        logger.exception("History fetch failed")

        raise HTTPException(
            status_code=500,
            detail=f"Could not load history: {exc}",
        )


@router.delete("/history/{analysis_id}")
async def delete_history_entry(
    analysis_id: str,
    user_id: str = Depends(get_current_user),
):
    """Delete one analysis belonging to the signed-in user."""

    from backend.database.supabase_db import delete_analysis

    try:
        success = await delete_analysis(
            analysis_id,
            user_id,
        )

        if not success:
            raise HTTPException(
                status_code=404,
                detail="Analysis not found or not owned by this user.",
            )

        return {
            "status": "deleted",
            "id": analysis_id,
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("History delete failed")

        raise HTTPException(
            status_code=500,
            detail=f"Could not delete: {exc}",
        )


@router.post("/generate-pdf")
async def generate_pdf(
    data: AnalysisResponse,
    user_id: str = Depends(get_current_user),
):
    from backend.services.report_generator import generate_html_reports
    from backend.services.pdf_export import generate_combined_pdf

    try:
        html_docs = generate_html_reports(data.model_dump())
        pdf_bytes = generate_combined_pdf(html_docs)

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": "attachment; filename=ats_report.pdf"
            },
        )

    except Exception as exc:
        logger.exception("Failed to generate PDF")

        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate PDF: {exc}",
        )


@router.get("/history/{analysis_id}/pdf")
async def generate_history_pdf(
    analysis_id: str,
    user_id: str = Depends(get_current_user),
):
    from backend.database.supabase_db import get_user_history
    from backend.services.report_generator import generate_html_reports
    from backend.services.pdf_export import generate_combined_pdf

    try:
        history = await get_user_history(user_id)

        analysis_data = next(
            (
                item["analysis_result"]
                for item in history
                if item["id"] == analysis_id
            ),
            None,
        )

        if not analysis_data:
            raise HTTPException(
                status_code=404,
                detail="Analysis not found",
            )

        html_docs = generate_html_reports(analysis_data)
        pdf_bytes = generate_combined_pdf(html_docs)

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": (
                    f"attachment; filename=ats_report_{analysis_id}.pdf"
                )
            },
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Failed to generate history PDF")

        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate PDF: {exc}",
        )
