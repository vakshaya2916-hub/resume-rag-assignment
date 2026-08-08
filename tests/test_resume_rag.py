from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from resume_rag import (
    CandidateMetadata,
    DeterministicHashEmbedder,
    LocalVectorStore,
    ResumeRAG,
    SectionAwareChunker,
    extract_candidate_metadata,
    extract_skills,
)


def test_skill_extraction_uses_canonical_names() -> None:
    skills = extract_skills("Built Python FastAPI services on AWS with K8s and PostgreSQL.")
    assert {"Python", "FastAPI", "AWS", "Kubernetes", "PostgreSQL"} <= set(skills)


def test_metadata_extraction() -> None:
    text = """Jane Example
Senior Data Engineer
jane@example.com
PROFESSIONAL SUMMARY
6 years of professional experience with Python, SQL, Spark, and Airflow.
EDUCATION
Master's in Data Science
"""
    metadata = extract_candidate_metadata(text, "resumes/jane.txt")
    assert metadata.candidate_name == "Jane Example"
    assert metadata.experience_years == 6
    assert {"Python", "SQL", "Spark", "Airflow"} <= set(metadata.skills)
    assert "Master's" in metadata.education


def test_section_chunker_preserves_headings() -> None:
    text = """Alex Smith
Backend Engineer

SUMMARY
Python engineer.

SKILLS
Python, FastAPI, PostgreSQL

EXPERIENCE
Built APIs.\n"""
    metadata = CandidateMetadata("Alex Smith", "resumes/alex.txt", ["Python"], 4, ["Bachelor's"])
    chunks = SectionAwareChunker(target_words=45, overlap_words=5).chunk_resume(text, metadata)
    sections = {chunk.metadata["section"] for chunk in chunks}
    assert {"Summary", "Skills", "Experience"} <= sections
    assert all(chunk.document.startswith(chunk.metadata["section"]) for chunk in chunks)


def test_hash_embeddings_are_deterministic_and_normalized() -> None:
    embedder = DeterministicHashEmbedder(dimension=128)
    first = embedder.encode_documents(["Python machine learning", "React web development"])
    second = embedder.encode_documents(["Python machine learning", "React web development"])
    assert np.allclose(first, second)
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0)


def test_local_vector_store_round_trip(tmp_path: Path) -> None:
    store = LocalVectorStore(tmp_path)
    store.upsert(
        ids=["a", "b"],
        documents=["Python ML", "React UI"],
        metadatas=[{"candidate_name": "A"}, {"candidate_name": "B"}],
        embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    result = store.query(np.array([1.0, 0.0], dtype=np.float32), n_results=1)
    assert result[0]["id"] == "a"
    reloaded = LocalVectorStore(tmp_path)
    assert reloaded.count() == 2


def test_offline_index_builds_dataset(project_root: Path | None = None) -> None:
    root = Path(__file__).resolve().parents[1]
    rag = ResumeRAG.offline(
        resumes_dir=root / "data" / "resumes",
        vector_db_path=root / "data" / "test_vector_db",
        manifest_path=root / "data" / "test_candidate_metadata.json",
    )
    stats = rag.build_index(reset=True)
    assert stats["resumes_indexed"] == 36
    assert stats["chunks_indexed"] >= 180
    assert rag.store.count() == stats["chunks_indexed"]
    Path(root / "data" / "test_candidate_metadata.json").unlink(missing_ok=True)
    import shutil
    shutil.rmtree(root / "data" / "test_vector_db", ignore_errors=True)
