"""Hybrid semantic and keyword resume-to-job matching engine.

The engine retrieves section-aware resume chunks from ``resume_rag.py``, groups
chunk evidence by candidate, enforces must-have requirements, and produces a
transparent 0-100 score with matched skills, excerpts, and plain-English reasons.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from resume_rag import (
    DEFAULT_MODEL_NAME,
    ResumeRAG,
    extract_skills,
)


@dataclass(slots=True)
class JobRequirements:
    """Structured constraints and preferences extracted from a job description."""

    critical_skills: list[str] = field(default_factory=list)
    must_have_skills: list[str] = field(default_factory=list)
    preferred_skills: list[str] = field(default_factory=list)
    minimum_experience_years: float = 0.0
    skill_year_requirements: dict[str, float] = field(default_factory=dict)
    required_education: str = ""

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


REQUIRED_MARKERS = re.compile(
    r"\b(?:must(?:\s+have)?|required|mandatory|minimum|essential|need(?:ed)?|at\s+least)\b",
    flags=re.IGNORECASE,
)
PREFERRED_MARKERS = re.compile(
    r"\b(?:preferred|nice\s+to\s+have|desirable|bonus|plus)\b",
    flags=re.IGNORECASE,
)


def _sentences(text: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?])\s+|\n+|[;•]+", text)
    return [re.sub(r"\s+", " ", piece).strip(" -\t") for piece in pieces if piece.strip()]


def _degree_requirement(text: str) -> str:
    lowered = text.lower()
    if re.search(r"\b(?:ph\.?d\.?|doctorate)\b", lowered):
        return "PhD"
    if re.search(r"\b(?:master(?:'s)?|m\.?s\.?|m\.?sc\.?|mba)\b", lowered):
        return "Master's"
    if re.search(r"\b(?:bachelor(?:'s)?|b\.?s\.?|b\.?sc\.?|b\.?e\.?|b\.?tech\.?)\b", lowered):
        return "Bachelor's"
    return ""


def extract_job_requirements(job_description: str) -> JobRequirements:
    """Extract critical skills, strict requirements, years, and education."""

    critical_skills = extract_skills(job_description)
    required: set[str] = set()
    preferred: set[str] = set()
    years: list[float] = []
    skill_years: dict[str, float] = {}

    for sentence in _sentences(job_description):
        sentence_skills = set(extract_skills(sentence))
        if REQUIRED_MARKERS.search(sentence):
            required.update(sentence_skills)
        if PREFERRED_MARKERS.search(sentence):
            preferred.update(sentence_skills)

        for match in re.finditer(
            r"\b(\d{1,2}(?:\.\d)?)\+?\s*(?:years?|yrs?)\b",
            sentence,
            flags=re.IGNORECASE,
        ):
            value = float(match.group(1))
            if value <= 45:
                years.append(value)
                # Associate a year requirement with skills in the local sentence.
                for skill in sentence_skills:
                    skill_years[skill] = max(skill_years.get(skill, 0.0), value)

    # When a JD uses a dedicated Requirements section, skills on bullet lines may
    # not repeat the word "required". Treat critical skills as must-have only when
    # the document explicitly labels the whole section as mandatory.
    if not required and re.search(r"\bmust[- ]have requirements?\b", job_description, re.I):
        required.update(critical_skills)

    return JobRequirements(
        critical_skills=critical_skills,
        must_have_skills=sorted(required, key=str.lower),
        preferred_skills=sorted(preferred - required, key=str.lower),
        minimum_experience_years=max(years, default=0.0),
        skill_year_requirements=dict(sorted(skill_years.items())),
        required_education=_degree_requirement(job_description),
    )


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return []


def _token_set(text: str) -> set[str]:
    stop = {
        "and",
        "the",
        "with",
        "for",
        "that",
        "this",
        "from",
        "will",
        "have",
        "years",
        "year",
        "role",
        "team",
        "work",
        "experience",
        "required",
        "preferred",
        "candidate",
        "using",
        "our",
        "you",
        "are",
    }
    return {
        token
        for token in re.findall(r"[a-z][a-z0-9+#./-]{2,}", text.lower())
        if token not in stop
    }


def _education_meets(candidate_degrees: list[str], required: str) -> bool:
    if not required:
        return True
    rank = {"": 0, "Diploma": 1, "Associate": 2, "Bachelor's": 3, "Master's": 4, "MBA": 4, "PhD": 5}
    candidate_rank = max((rank.get(item, 0) for item in candidate_degrees), default=0)
    return candidate_rank >= rank.get(required, 0)


def _trim_excerpt(text: str, limit: int = 260) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


class JobMatcher:
    """Retrieve, filter, rank, and explain candidate matches."""

    SECTION_WEIGHTS = {
        "Experience": 1.00,
        "Skills": 0.96,
        "Projects": 0.90,
        "Summary": 0.82,
        "Profile": 0.80,
        "Certifications": 0.65,
        "Education": 0.55,
    }

    def __init__(self, rag: ResumeRAG) -> None:
        self.rag = rag

    @staticmethod
    def _candidate_semantic_score(chunks: list[dict[str, Any]]) -> float:
        weighted: list[float] = []
        for chunk in sorted(chunks, key=lambda item: item["similarity"], reverse=True)[:5]:
            section = str(chunk["metadata"].get("section", "Profile"))
            weighted.append(float(chunk["similarity"]) * JobMatcher.SECTION_WEIGHTS.get(section, 0.75))
        if not weighted:
            return 0.0
        # Max evidence matters most, with two supporting chunks preventing one
        # coincidental sentence from dominating a resume.
        weighted.sort(reverse=True)
        coefficients = [0.55, 0.27, 0.12, 0.04, 0.02]
        return sum(value * coefficients[index] for index, value in enumerate(weighted))

    @staticmethod
    def _normalize_scores(values: dict[str, float]) -> dict[str, float]:
        if not values:
            return {}
        minimum = min(values.values())
        maximum = max(values.values())
        if math.isclose(maximum, minimum):
            return {key: 1.0 for key in values}
        return {key: (value - minimum) / (maximum - minimum) for key, value in values.items()}

    @staticmethod
    def _must_have_failures(
        requirements: JobRequirements,
        candidate_skills: set[str],
        experience_years: float,
        education: list[str],
    ) -> list[str]:
        failures: list[str] = []
        missing = sorted(set(requirements.must_have_skills) - candidate_skills, key=str.lower)
        if missing:
            failures.append("missing required skills: " + ", ".join(missing))
        if requirements.minimum_experience_years and experience_years < requirements.minimum_experience_years:
            failures.append(
                f"{experience_years:g} years is below the {requirements.minimum_experience_years:g}-year minimum"
            )
        if not _education_meets(education, requirements.required_education):
            failures.append(f"does not meet required education: {requirements.required_education}")
        return failures

    @staticmethod
    def _reasoning(
        *,
        requirements: JobRequirements,
        matched_skills: list[str],
        candidate_skills: set[str],
        years: float,
        sections: list[str],
        semantic_score: float,
    ) -> str:
        total = len(requirements.critical_skills)
        if total:
            skill_sentence = f"Matched {len(matched_skills)} of {total} critical skills"
            if matched_skills:
                skill_sentence += ": " + ", ".join(matched_skills[:8])
            skill_sentence += "."
        else:
            skill_sentence = "The resume is semantically aligned with the job description."

        if requirements.minimum_experience_years:
            comparison = "meets" if years >= requirements.minimum_experience_years else "does not meet"
            experience_sentence = (
                f"The candidate reports {years:g} years of experience and {comparison} the "
                f"{requirements.minimum_experience_years:g}-year minimum."
            )
        else:
            experience_sentence = f"The candidate reports {years:g} years of experience."

        evidence_sentence = (
            "Strongest evidence appears in " + ", ".join(sections[:3]) + " sections."
            if sections
            else "Evidence is distributed across the resume."
        )
        return f"{skill_sentence} {experience_sentence} {evidence_sentence} Semantic relevance {semantic_score:.0%}."

    def match(
        self,
        job_description: str,
        *,
        top_k: int = 10,
        enforce_must_have: bool = True,
        mode: str = "hybrid",
    ) -> dict[str, Any]:
        """Return the required JSON-compatible job matching output."""

        if not job_description.strip():
            raise ValueError("job_description must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if mode not in {"hybrid", "semantic"}:
            raise ValueError("mode must be 'hybrid' or 'semantic'")
        if self.rag.store.count() == 0:
            raise RuntimeError("The vector index is empty. Run resume_rag.py build first.")

        started = time.perf_counter()
        requirements = extract_job_requirements(job_description)
        # The dataset is small enough to retrieve all chunks. Grouping them by
        # candidate ensures a relevant resume is not lost because one candidate
        # has several highly similar sections.
        chunk_pool = self.rag.semantic_search(
            job_description,
            top_k=max(self.rag.store.count(), top_k * 12),
        )

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for chunk in chunk_pool:
            path = str(chunk["metadata"].get("resume_path", ""))
            if path:
                grouped[path].append(chunk)

        raw_semantic = {
            path: self._candidate_semantic_score(chunks) for path, chunks in grouped.items()
        }
        normalized_semantic = self._normalize_scores(raw_semantic)
        job_tokens = _token_set(job_description)
        rows: list[dict[str, Any]] = []
        filtered_out = 0

        for resume_path, chunks in grouped.items():
            chunks.sort(key=lambda item: item["similarity"], reverse=True)
            metadata = chunks[0]["metadata"]
            candidate_name = str(metadata.get("candidate_name") or Path(resume_path).stem)
            candidate_skills = set(_as_list(metadata.get("skills") or metadata.get("skills_csv")))
            education = _as_list(metadata.get("education") or metadata.get("education_csv"))
            years = float(metadata.get("experience_years") or 0.0)
            failures = self._must_have_failures(requirements, candidate_skills, years, education)
            if enforce_must_have and failures:
                filtered_out += 1
                continue

            matched_skills = sorted(
                set(requirements.critical_skills) & candidate_skills,
                key=lambda value: requirements.critical_skills.index(value),
            )
            skill_coverage = (
                len(matched_skills) / len(requirements.critical_skills)
                if requirements.critical_skills
                else 0.5
            )
            candidate_tokens = _token_set(" ".join(chunk["document"] for chunk in chunks))
            lexical_overlap = len(job_tokens & candidate_tokens) / max(1, len(job_tokens))
            keyword_score = 0.78 * skill_coverage + 0.22 * min(1.0, lexical_overlap * 2.4)
            experience_score = (
                min(1.0, years / requirements.minimum_experience_years)
                if requirements.minimum_experience_years
                else min(1.0, years / 5.0) if years else 0.5
            )
            education_score = 1.0 if _education_meets(education, requirements.required_education) else 0.0
            semantic_score = normalized_semantic.get(resume_path, 0.0)

            if mode == "semantic":
                combined = semantic_score
            else:
                combined = (
                    0.45 * semantic_score
                    + 0.38 * keyword_score
                    + 0.12 * experience_score
                    + 0.05 * education_score
                )
                # A candidate that fails optional/non-enforced must-haves can still
                # be inspected but receives a transparent score reduction.
                if failures:
                    combined *= 0.72

            evidence: list[dict[str, Any]] = []
            used_sections: set[str] = set()
            for chunk in chunks:
                section = str(chunk["metadata"].get("section", "Profile"))
                if section in used_sections and len(evidence) < 2:
                    continue
                evidence.append(chunk)
                used_sections.add(section)
                if len(evidence) == 3:
                    break
            sections = [str(item["metadata"].get("section", "Profile")) for item in evidence]

            rows.append(
                {
                    "candidate_name": candidate_name,
                    "resume_path": resume_path,
                    "match_score": int(round(max(0.0, min(1.0, combined)) * 100)),
                    "matched_skills": matched_skills,
                    "relevant_excerpts": [_trim_excerpt(item["document"]) for item in evidence],
                    "reasoning": self._reasoning(
                        requirements=requirements,
                        matched_skills=matched_skills,
                        candidate_skills=candidate_skills,
                        years=years,
                        sections=sections,
                        semantic_score=raw_semantic.get(resume_path, 0.0),
                    ),
                    "matched_sections": sections,
                    "experience_years": years,
                    "education": education,
                    "score_breakdown": {
                        "semantic": round(semantic_score * 100, 2),
                        "keyword": round(keyword_score * 100, 2),
                        "experience": round(experience_score * 100, 2),
                        "education": round(education_score * 100, 2),
                    },
                    "requirement_failures": failures,
                }
            )

        rows.sort(
            key=lambda row: (
                -row["match_score"],
                -len(row["matched_skills"]),
                -row["experience_years"],
                row["candidate_name"].lower(),
            )
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        return {
            "job_description": job_description.strip(),
            "top_matches": rows[:top_k],
            "requirements": requirements.as_json(),
            "search_mode": mode,
            "must_have_filter_enabled": enforce_must_have,
            "candidate_pool_size": len(grouped),
            "filtered_candidate_count": filtered_out,
            "retrieval_latency_ms": round(elapsed_ms, 2),
        }


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank resumes against a job description.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--job", help="Path to a job-description text file.")
    source.add_argument("--text", help="Job description supplied directly on the command line.")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--mode", choices=["hybrid", "semantic"], default="hybrid")
    parser.add_argument("--no-filter", action="store_true", help="Do not remove must-have failures.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the resume index first.")
    parser.add_argument("--offline", action="store_true", help="Use deterministic offline embeddings/store.")
    parser.add_argument("--resumes-dir")
    parser.add_argument("--vector-db")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output", help="Write JSON output to this path.")
    return parser


def _load_job(args: argparse.Namespace) -> str:
    if args.text:
        return args.text
    path = Path(args.job)
    if not path.exists():
        raise FileNotFoundError(f"Job description not found: {path}")
    return path.read_text(encoding="utf-8")


def _build_rag(args: argparse.Namespace) -> ResumeRAG:
    root = _project_root()
    resumes = Path(args.resumes_dir or root / "data" / "resumes")
    if args.offline:
        return ResumeRAG.offline(
            resumes_dir=resumes,
            vector_db_path=Path(args.vector_db or root / "data" / "offline_vector_db"),
            manifest_path=root / "data" / "candidate_metadata.json",
        )
    return ResumeRAG(
        resumes_dir=resumes,
        vector_db_path=Path(args.vector_db or root / "data" / "chroma_db"),
        backend="chroma",
        embedder_provider="sentence-transformers",
        model_name=args.model,
        manifest_path=root / "data" / "candidate_metadata.json",
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        job_description = _load_job(args)
        rag = _build_rag(args)
        if args.rebuild or rag.store.count() == 0:
            stats = rag.build_index(reset=True)
            print(
                f"Indexed {stats['resumes_indexed']} resumes into {stats['chunks_indexed']} chunks "
                f"using {stats['embedder']}.",
                file=sys.stderr,
            )
        result = JobMatcher(rag).match(
            job_description,
            top_k=args.top_k,
            enforce_must_have=not args.no_filter,
            mode=args.mode,
        )
        rendered = json.dumps(result, indent=2, ensure_ascii=False)
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered + "\n", encoding="utf-8")
            print(f"Saved results to {output}", file=sys.stderr)
        print(rendered)
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
