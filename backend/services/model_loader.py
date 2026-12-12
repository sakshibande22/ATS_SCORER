
import logging
import threading

from backend.core.config import (
    SPACY_MODEL_PRIMARY,
    SPACY_MODEL_SECONDARY,
    SENTENCE_TRANSFORMER_MODEL,
)

logger = logging.getLogger("ats_resume_scorer")

_model_lock = threading.Lock()


def get_models(app):
    # Reuse already loaded models.
    if app.state.nlp is not None and app.state.embedder is not None:
        return app.state.nlp, app.state.embedder

    with _model_lock:
        # Check again after acquiring the lock.
        if app.state.nlp is None:
            logger.info("Loading spaCy model: %s", SPACY_MODEL_PRIMARY)

            import spacy

            try:
                app.state.nlp = spacy.load(SPACY_MODEL_PRIMARY)
            except OSError:
                logger.warning(
                    "Primary spaCy model unavailable. Loading fallback: %s",
                    SPACY_MODEL_SECONDARY,
                )
                app.state.nlp = spacy.load(SPACY_MODEL_SECONDARY)

        if app.state.embedder is None:
            logger.info(
                "Loading SentenceTransformer: %s",
                SENTENCE_TRANSFORMER_MODEL,
            )

            from sentence_transformers import SentenceTransformer

            app.state.embedder = SentenceTransformer(
                SENTENCE_TRANSFORMER_MODEL,
                device="cpu",
            )

        logger.info("NLP models loaded successfully.")

    return app.state.nlp, app.state.embedder
