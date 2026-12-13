
from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Dict, Optional, Any

from rapidfuzz import fuzz

from backend.utils.matching import fuzzy_match_keywords, normalize_skill


# Common technical skills used for lightweight JD skill extraction.
KNOWN_SKILLS = {
    "python", "java", "javascript", "typescript", "c", "c++", "c#",
    "html", "css", "react", "react.js", "angular", "vue", "node.js",
    "express.js", "django", "flask", "fastapi", "spring boot",
    "mongodb", "mysql", "postgresql", "sqlite", "redis", "sql",
    "firebase", "aws", "azure", "google cloud", "docker", "kubernetes",
    "git", "github", "linux", "rest api", "graphql",
    "machine learning", "deep learning", "artificial intelligence",
    "nlp", "natural language processing", "pytorch", "tensorflow",
    "scikit-learn", "pandas", "numpy", "data analysis", "data science",
    "power bi", "tableau", "excel", "statistics",
    "computer vision", "opencv", "transformers",
    "communication", "problem solving", "teamwork",
    "data structures", "algorithms", "dsa", "oop",
    "mern", "full stack", "backend development", "frontend development",
}

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "of", "in",
    "on", "at", "to", "for", "from", "with", "by", "as", "is", "are",
    "was", "were", "be", "been", "being", "this", "that", "these",
    "those", "it", "its", "we", "you", "your", "our", "their",
    "will", "can", "should", "must", "have", "has", "had", "do",
    "does", "did", "not", "about", "into", "across", "using",
    "use", "used", "work", "working", "experience", "ability",
    "skills", "skill", "knowledge", "role", "job", "candidate",
    "required", "preferred", "responsibilities", "requirements",
}


def _tokenize(text: str) -> List[str]:
    """Convert text into normalized words and useful technical terms."""
    if not text:
        return []

    words = re.findall(r"[a-zA-Z0-9+#.]+", text.lower())

    return [
        word.strip(".")
        for word in words
        if len(word.strip(".")) > 1
        and word not in STOP_WORDS
    ]


def _tfidf_similarity(text1: str, text2: str) -> float:
    """
    Calculate lightweight TF-IDF cosine similarity without
    SentenceTransformer, PyTorch, spaCy, or NumPy.
    """
    tokens1 = _tokenize(text1)
    tokens2 = _tokenize(text2)

    if not tokens1 or not tokens2:
        return 0.0

    count1 = Counter(tokens1)
    count2 = Counter(tokens2)

    vocabulary = set(count1) | set(count2)

    # Document frequency across the two documents.
    idf = {
        word: math.log(3 / (1 + int(word in count1) + int(word in count2))) + 1
        for word in vocabulary
    }

    vector1 = {
        word: (1 + math.log(count1[word])) * idf[word]
        for word in count1
    }

    vector2 = {
        word: (1 + math.log(count2[word])) * idf[word]
        for word in count2
    }

    dot_product = sum(
        vector1.get(word, 0.0) * vector2.get(word, 0.0)
        for word in vocabulary
    )

    norm1 = math.sqrt(sum(value ** 2 for value in vector1.values()))
    norm2 = math.sqrt(sum(value ** 2 for value in vector2.values()))

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return max(0.0, min(1.0, dot_product / (norm1 * norm2)))


def calculate_semantic_similarity(
    resume_text: str,
    jd_text: str,
    embedder: Optional[Any] = None,
) -> float:
    """
    Lightweight text similarity.

    The embedder parameter is retained for backward compatibility,
    but is no longer used.
    """
    return _tfidf_similarity(resume_text[:10000], jd_text[:10000])


def identify_matched_keywords(
    resume_keywords: List[str],
    jd_keywords: List[str],
) -> List[str]:
    result = fuzzy_match_keywords(
        resume_keywords,
        jd_keywords,
        threshold=80,
    )
    return result["matched"]


def identify_missing_keywords(
    resume_keywords: List[str],
    jd_keywords: List[str],
    top_n: int = 15,
) -> List[str]:
    result = fuzzy_match_keywords(
        resume_keywords,
        jd_keywords,
        threshold=80,
    )
    return result["missing"][:top_n]


def analyze_skills_gap(
    resume_skills: List[str],
    jd_text: str,
    nlp: Optional[Any] = None,
) -> List[str]:
    """
    Extract known skills from a job description without spaCy.
    The nlp parameter is retained for backward compatibility.
    """
    jd_lower = jd_text.lower()

    resume_normalized = {
        normalize_skill(skill)
        for skill in resume_skills
        if skill
    }

    missing_skills = []

    # Match longer skill names first.
    for skill in sorted(KNOWN_SKILLS, key=len, reverse=True):
        pattern = r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])"

        if not re.search(pattern, jd_lower):
            continue

        normalized = normalize_skill(skill)

        if normalized in resume_normalized:
            continue

        best_score = max(
            (
                fuzz.token_sort_ratio(normalized, existing)
                for existing in resume_normalized
            ),
            default=0,
        )

        if best_score < 85:
            missing_skills.append(skill)

    return sorted(set(missing_skills))[:20]


def calculate_match_percentage(
    resume_keywords: List[str],
    jd_keywords: List[str],
    semantic_similarity: float,
) -> float:
    if not jd_keywords:
        return 0.0

    matched = identify_matched_keywords(
        resume_keywords,
        jd_keywords,
    )

    keyword_overlap = min(1.0, len(matched) / len(jd_keywords))

    match_percentage = (
        keyword_overlap * 0.6
        + semantic_similarity * 0.4
    ) * 100

    return round(max(0.0, min(100.0, match_percentage)), 2)


def compare_resume_with_jd(
    resume_text: str,
    resume_keywords: List[str],
    resume_skills: List[str],
    jd_text: str,
    jd_keywords: List[str],
    embedder: Optional[Any] = None,
    nlp: Optional[Any] = None,
) -> Dict:
    """
    Compare resume and job description using lightweight
    TF-IDF similarity and fuzzy keyword matching.
    """

    semantic_similarity = calculate_semantic_similarity(
        resume_text,
        jd_text,
    )

    matched_keywords = identify_matched_keywords(
        resume_keywords,
        jd_keywords,
    )

    missing_keywords = identify_missing_keywords(
        resume_keywords,
        jd_keywords,
    )

    skills_gap = analyze_skills_gap(
        resume_skills,
        jd_text,
    )

    match_percentage = calculate_match_percentage(
        resume_keywords,
        jd_keywords,
        semantic_similarity,
    )

    return {
        "match_percentage": match_percentage,
        "semantic_similarity": semantic_similarity,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "skills_gap": skills_gap,
    }
