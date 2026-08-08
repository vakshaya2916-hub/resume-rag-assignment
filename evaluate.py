"""Evaluate semantic-only and hybrid resume retrieval.

Metrics:
* Precision@5
* Recall@10
* Mean Reciprocal Rank (MRR)
* nDCG@10
* mean and p95 end-to-end retrieval latency

Gold labels are intentionally small, human-readable relevance sets stored in
``data/evaluation/gold_labels.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from job_matcher import JobMatcher
from resume_rag import DEFAULT_MODEL_NAME, ResumeRAG


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / max(1, len(relevant))


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for index, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / index
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum((1.0 / math.log2(index + 2)) for index, item in enumerate(ranked[:k]) if item in relevant)
    ideal_hits = min(k, len(relevant))
    ideal = sum(1.0 / math.log2(index + 2) for index in range(ideal_hits))
    return dcg / ideal if ideal else 0.0


def evaluate(
    root: Path,
    *,
    offline: bool = False,
    rebuild: bool = False,
    model_name: str = DEFAULT_MODEL_NAME,
) -> dict[str, Any]:
    resumes_dir = root / "data" / "resumes"
    if offline:
        rag = ResumeRAG.offline(
            resumes_dir=resumes_dir,
            vector_db_path=root / "data" / "offline_vector_db",
            manifest_path=root / "data" / "candidate_metadata.json",
        )
    else:
        rag = ResumeRAG(
            resumes_dir=resumes_dir,
            vector_db_path=root / "data" / "chroma_db",
            backend="chroma",
            embedder_provider="sentence-transformers",
            model_name=model_name,
            manifest_path=root / "data" / "candidate_metadata.json",
        )
    if rebuild or rag.store.count() == 0:
        build_stats = rag.build_index(reset=True)
    else:
        build_stats = {"vector_count": rag.store.count(), "reused_existing_index": True}

    gold: dict[str, list[str]] = json.loads(
        (root / "data" / "evaluation" / "gold_labels.json").read_text(encoding="utf-8")
    )
    matcher = JobMatcher(rag)
    per_query: list[dict[str, Any]] = []

    for mode in ("semantic", "hybrid"):
        for job_filename, relevant_filenames in gold.items():
            job_text = (root / "data" / "job_descriptions" / job_filename).read_text(encoding="utf-8")
            started = time.perf_counter()
            result = matcher.match(
                job_text,
                top_k=10,
                enforce_must_have=False,
                mode=mode,
            )
            latency_ms = (time.perf_counter() - started) * 1000
            ranked = [Path(item["resume_path"]).name for item in result["top_matches"]]
            relevant = set(relevant_filenames)
            per_query.append(
                {
                    "mode": mode,
                    "job_description": job_filename,
                    "precision_at_5": precision_at_k(ranked, relevant, 5),
                    "recall_at_10": recall_at_k(ranked, relevant, 10),
                    "mrr": reciprocal_rank(ranked, relevant),
                    "ndcg_at_10": ndcg_at_k(ranked, relevant, 10),
                    "latency_ms": latency_ms,
                    "top_10": ranked,
                }
            )

    summaries: dict[str, Any] = {}
    for mode in ("semantic", "hybrid"):
        rows = [row for row in per_query if row["mode"] == mode]
        latencies = [row["latency_ms"] for row in rows]
        summaries[mode] = {
            "query_count": len(rows),
            "precision_at_5": statistics.fmean(row["precision_at_5"] for row in rows),
            "recall_at_10": statistics.fmean(row["recall_at_10"] for row in rows),
            "mrr": statistics.fmean(row["mrr"] for row in rows),
            "ndcg_at_10": statistics.fmean(row["ndcg_at_10"] for row in rows),
            "mean_latency_ms": statistics.fmean(latencies),
            "p95_latency_ms": float(np.percentile(latencies, 95)),
        }

    payload = {
        "evaluation_note": (
            "Offline metrics use deterministic hashing vectors so the notebook and tests are reproducible. "
            "Run without --offline to evaluate the Hugging Face + Chroma production path."
            if offline
            else "Metrics use the Hugging Face SentenceTransformer and ChromaDB production path."
        ),
        "dataset": {
            "resume_count": 36,
            "job_description_count": len(gold),
            "gold_label_file": "data/evaluation/gold_labels.json",
        },
        "build": build_stats,
        "summary": summaries,
        "per_query": per_query,
    }
    return payload


def save_outputs(root: Path, payload: dict[str, Any]) -> None:
    outputs = root / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "performance_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (outputs / "retrieval_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "mode",
            "job_description",
            "precision_at_5",
            "recall_at_10",
            "mrr",
            "ndcg_at_10",
            "latency_ms",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in payload["per_query"]:
            writer.writerow({field: row[field] for field in fields})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate resume retrieval quality and latency.")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--root", default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    root = Path(args.root)
    payload = evaluate(root, offline=args.offline, rebuild=args.rebuild, model_name=args.model)
    save_outputs(root, payload)
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
