from __future__ import annotations

from pathlib import Path

from job_matcher import JobMatcher, extract_job_requirements
from resume_rag import ResumeRAG


def _rag() -> ResumeRAG:
    root = Path(__file__).resolve().parents[1]
    rag = ResumeRAG.offline(
        resumes_dir=root / "data" / "resumes",
        vector_db_path=root / "data" / "offline_vector_db",
        manifest_path=root / "data" / "candidate_metadata.json",
    )
    if rag.store.count() == 0:
        rag.build_index(reset=True)
    return rag


def test_requirement_parser_detects_must_haves() -> None:
    requirements = extract_job_requirements(
        "Required: 5+ years with Python and Machine Learning. Preferred: AWS and Docker."
    )
    assert requirements.minimum_experience_years == 5
    assert {"Python", "Machine Learning"} <= set(requirements.must_have_skills)
    assert {"AWS", "Docker"} <= set(requirements.preferred_skills)


def test_hybrid_match_output_schema() -> None:
    root = Path(__file__).resolve().parents[1]
    job = (root / "data" / "job_descriptions" / "senior_data_engineer.txt").read_text(encoding="utf-8")
    result = JobMatcher(_rag()).match(job, top_k=10, enforce_must_have=False)
    assert result["job_description"].startswith("Senior Data Engineer")
    assert len(result["top_matches"]) == 10
    required_keys = {
        "candidate_name",
        "resume_path",
        "match_score",
        "matched_skills",
        "relevant_excerpts",
        "reasoning",
    }
    assert required_keys <= set(result["top_matches"][0])
    assert 0 <= result["top_matches"][0]["match_score"] <= 100


def test_relevant_candidate_ranks_first_for_ml_job() -> None:
    root = Path(__file__).resolve().parents[1]
    job = (root / "data" / "job_descriptions" / "senior_machine_learning_engineer.txt").read_text(encoding="utf-8")
    result = JobMatcher(_rag()).match(job, top_k=5, enforce_must_have=False)
    names = [row["candidate_name"] for row in result["top_matches"]]
    assert names[0] in {"John Doe", "Priya Nair", "Sarah Chen"}
    assert "John Doe" in names[:3]


def test_must_have_filter_removes_underqualified_candidates() -> None:
    root = Path(__file__).resolve().parents[1]
    job = (root / "data" / "job_descriptions" / "qa_automation_engineer.txt").read_text(encoding="utf-8")
    result = JobMatcher(_rag()).match(job, top_k=10, enforce_must_have=True)
    assert all(row["experience_years"] >= 4 for row in result["top_matches"])
    assert all("Selenium" in row["matched_skills"] for row in result["top_matches"])
