from __future__ import annotations

import json
from pathlib import Path

from evaluate import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from fs_tools import read_file


def test_dataset_meets_assignment_minimums() -> None:
    root = Path(__file__).resolve().parents[1]
    resumes = list((root / "data" / "resumes").iterdir())
    jobs = list((root / "data" / "job_descriptions").glob("*.txt"))
    assert len(resumes) >= 30
    assert len(jobs) >= 5
    assert {path.suffix for path in resumes} == {".pdf", ".docx", ".txt"}


def test_every_resume_is_readable() -> None:
    root = Path(__file__).resolve().parents[1]
    for path in (root / "data" / "resumes").iterdir():
        result = read_file(str(path))
        assert result["success"], path.name
        assert result["metadata"]["word_count"] >= 80, path.name


def test_gold_labels_reference_existing_files() -> None:
    root = Path(__file__).resolve().parents[1]
    gold = json.loads((root / "data" / "evaluation" / "gold_labels.json").read_text())
    existing = {path.name for path in (root / "data" / "resumes").iterdir()}
    assert len(gold) >= 5
    assert all(set(labels) <= existing for labels in gold.values())


def test_metric_functions() -> None:
    ranked = ["a", "x", "b", "c"]
    relevant = {"a", "b"}
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 3) == 1.0
    assert reciprocal_rank(ranked, relevant) == 1.0
    assert 0 < ndcg_at_k(ranked, relevant, 4) <= 1
