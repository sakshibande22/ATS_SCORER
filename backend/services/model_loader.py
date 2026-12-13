
import logging

logger = logging.getLogger("ats_resume_scorer")


def get_models(app):
    """
    Lightweight mode for Render Free.

    Do not load spaCy or SentenceTransformer locally.
    Return None values so the analysis pipeline uses
    lightweight keyword and fuzzy matching instead.
    """

    app.state.nlp = None
    app.state.embedder = None

    logger.info("Lightweight analysis enabled. NLP models are disabled.")

    return None, None
