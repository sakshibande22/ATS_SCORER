
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Any

from backend.services.groq_parser import parse_resume, parse_job_description
from backend.services.jd_matcher import compare_resume_with_jd
from backend.services.feedback_engine import analyze_issues, generate_issues_summary
from backend.services.ats_scorer import (
    calculate_overall_score,
    validate_skills_with_projects,
)

logger = logging.getLogger("ats_resume_scorer")


def analyze_full_resume(
    resume_text: str,
    nlp: Optional[Any] = None,
    embedder: Optional[Any] = None,
    job_description: Optional[str] = None,
) -> Dict:

    parsed_resume = parse_resume(resume_text)

    if not isinstance(parsed_resume, dict):
        raise ValueError("Resume parsing did not return valid structured data.")

    logger.info(
        "Groq parsed summary: %r",
        str(parsed_resume.get("professional_summary", ""))[:100],
    )
    logger.info(
        "Groq parsed skills count: %s",
        len(parsed_resume.get("skills", [])),
    )

    skills = parsed_resume.get("skills", [])
    projects = parsed_resume.get("projects", [])
    keywords = parsed_resume.get("keywords", [])
    action_verbs = parsed_resume.get("action_verbs", [])

    experience_entries = parsed_resume.get("experience", [])

    experience_months = sum(
        int(e.get("duration_months", 0) or 0)
        for e in experience_entries
        if isinstance(e, dict)
    )

    contact_info = {
        "email": parsed_resume.get("email"),
        "phone": parsed_resume.get("phone"),
        "linkedin": parsed_resume.get("linkedin"),
        "github": parsed_resume.get("github"),
        "portfolio": None,
    }

    skill_validation = validate_skills_with_projects(
        skills=skills,
        projects=projects,
        experience_entries=experience_entries,
        embedder=None,
    )

    if not isinstance(skill_validation, dict):
        skill_validation = {}

    validated_raw = skill_validation.get("validated_skills", [])
    unvalidated_raw = skill_validation.get("unvalidated_skills", [])

    validated_raw = validated_raw if isinstance(validated_raw, list) else []
    unvalidated_raw = unvalidated_raw if isinstance(unvalidated_raw, list) else []

    jd_comparison_result = None
    jd_keywords = None

    if job_description and job_description.strip():

        parsed_jd = parse_job_description(job_description.strip())

        jd_keywords = list(set(
            parsed_jd.get("keywords", [])
            + parsed_jd.get("required_skills", [])
            + parsed_jd.get("preferred_skills", [])
        ))

        jd_comparison_result = compare_resume_with_jd(
            resume_text=resume_text,
            resume_keywords=keywords,
            resume_skills=skills,
            jd_text=job_description.strip(),
            jd_keywords=jd_keywords,
            embedder=None,
            nlp=None,
        )

    from backend.utils.file_utils import (
        get_default_grammar_results,
        get_default_location_results,
    )

    grammar_results = get_default_grammar_results()
    location_results = get_default_location_results()

    scores = calculate_overall_score(
        text=resume_text,
        parsed_resume=parsed_resume,
        skills=skills,
        keywords=keywords,
        action_verbs=action_verbs,
        skill_validation_results=skill_validation,
        grammar_results=grammar_results,
        location_results=location_results,
        jd_keywords=jd_keywords,
        experience_months=experience_months,
    )

    detailed_feedback = analyze_issues(
        resume_text=resume_text,
        parsed_resume=parsed_resume,
        skills=skills,
        projects=projects,
        action_verbs=action_verbs,
        skill_validation=skill_validation,
        scores=scores,
        contact_info=contact_info,
    )

    issues_summary = generate_issues_summary(detailed_feedback)

    total_skills = len(validated_raw) + len(unvalidated_raw)

    validation_pct = round(
        len(validated_raw) / total_skills * 100, 1
    ) if total_skills else 0

    skill_validation_details = {
        "validated": [
            {
                "skill": (
                    item.get("skill", "")
                    if isinstance(item, dict)
                    else str(item)
                ),
                "projects": (
                    item.get("projects", [])
                    if isinstance(item, dict)
                    else []
                ),
            }
            for item in validated_raw
        ],
        "unvalidated": unvalidated_raw,
        "total": total_skills,
        "validated_count": len(validated_raw),
        "validation_pct": validation_pct,
    }

    strengths = _generate_strengths(
        parsed_resume,
        skills,
        projects,
        action_verbs,
        skill_validation,
        scores,
    )

    return {
        "ATS_score": scores["overall_score"],
        "ats_score": scores["overall_score"],
        "component_scores": {
            "formatting": scores["formatting_score"],
            "keywords": scores["keywords_score"],
            "content": scores["content_score"],
            "skill_validation": scores["skill_validation_score"],
            "ats_compatibility": scores["ats_compatibility_score"],
        },
        "issues_summary": issues_summary,
        "detailed_feedback": detailed_feedback,
        "jd_match_analysis": jd_comparison_result,
        "jd_comparison": jd_comparison_result,
        "skills": skills,
        "matched_keywords": (
            jd_comparison_result["matched_keywords"]
            if jd_comparison_result
            else list(keywords[:20])
        ),
        "missing_keywords": (
            jd_comparison_result["missing_keywords"]
            if jd_comparison_result
            else []
        ),
        "strengths": strengths,
        "interpretation": scores.get("overall_interpretation", ""),
        "skill_validation_details": skill_validation_details,
        "experience_months": experience_months,
    }


def _generate_strengths(
    parsed_resume: Dict,
    skills: List,
    projects: List,
    action_verbs: List,
    skill_validation: Dict,
    scores: Dict,
) -> List[str]:

    strengths = []

    if parsed_resume.get("experience"):
        strengths.append("Has a dedicated Experience section")

    if parsed_resume.get("projects") or projects:
        strengths.append("Includes a Projects section showcasing applied skills")

    if parsed_resume.get("education"):
        strengths.append("Education section is present")

    if skills:
        strengths.append("Clear Skills section with listed technologies")

    summary = parsed_resume.get("professional_summary") or ""
    if str(summary).strip():
        strengths.append("Professional Summary provides a quick overview")

    if len(skills) >= 8:
        strengths.append(f"Strong skill set — {len(skills)} skills detected")

    if len(action_verbs) >= 5:
        strengths.append(
            f"Uses {len(action_verbs)} strong action verbs in bullet points"
        )

    validated = skill_validation.get("validated_skills", [])

    if len(validated) >= 3:
        strengths.append(
            f"{len(validated)} skills are backed by project/experience evidence"
        )

    if scores.get("formatting_score", 0) >= 16:
        strengths.append("Well-formatted and ATS-friendly structure")

    if scores.get("content_score", 0) >= 20:
        strengths.append(
            "Content quality is high with measurable achievements"
        )

    return strengths
