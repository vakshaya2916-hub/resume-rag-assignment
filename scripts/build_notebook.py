"""Create and execute the assignment experimentation notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "resume_rag_experiments.ipynb"


def code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip())


def markdown(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(source.strip())


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    }
    nb["cells"] = [
        markdown(
            """
# Resume RAG and Job Matching Experiments

This notebook documents the Milestone 2 experiments for section-aware chunking,
metadata extraction, retrieval quality, hybrid ranking, and latency. The checked-in
outputs use the deterministic offline embedding backend so the notebook remains
reproducible without an API key or model download. The production implementation
uses a Hugging Face SentenceTransformer with ChromaDB.
"""
        ),
        markdown(
            """
## 1. Environment and dataset

The dataset is synthetic: all candidate identities, employers, contact details,
and achievements are fictional. It contains 36 resumes across PDF, DOCX, and TXT,
plus six job descriptions with manually defined relevance labels.
"""
        ),
        code(
            """
from pathlib import Path
import json
import sys
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fs_tools import read_file
from resume_rag import ResumeRAG, SectionAwareChunker, extract_candidate_metadata
from job_matcher import JobMatcher
from evaluate import evaluate, save_outputs

manifest = json.loads((ROOT / "data" / "dataset_manifest.json").read_text())
summary = pd.DataFrame([
    {"dataset_item": "Resumes", "count": manifest["resume_count"]},
    {"dataset_item": "Job descriptions", "count": manifest["job_description_count"]},
    {"dataset_item": "PDF resumes", "count": manifest["format_counts"]["pdf"]},
    {"dataset_item": "DOCX resumes", "count": manifest["format_counts"]["docx"]},
    {"dataset_item": "TXT resumes", "count": manifest["format_counts"]["txt"]},
])
summary
"""
        ),
        markdown(
            """
## 2. Section-aware chunking

A resume is first divided by headings such as Summary, Skills, Experience,
Education, Projects, and Certifications. Long sections are then split into bounded
chunks with overlap, while every chunk retains its original section label.
"""
        ),
        code(
            """
sample_path = sorted((ROOT / "data" / "resumes").glob("*.pdf"))[0]
sample = read_file(str(sample_path))
metadata = extract_candidate_metadata(sample["content"], sample_path.relative_to(ROOT))
chunker = SectionAwareChunker(target_words=145, overlap_words=24)
chunks = chunker.chunk_resume(sample["content"], metadata)

pd.DataFrame([
    {
        "chunk": index,
        "section": chunk.metadata["section"],
        "words": chunk.metadata["word_count"],
        "preview": chunk.document.replace("\\n", " ")[:120] + "...",
    }
    for index, chunk in enumerate(chunks)
])
"""
        ),
        markdown("## 3. Extracted metadata"),
        code(
            """
pd.DataFrame([{
    "candidate_name": metadata.candidate_name,
    "experience_years": metadata.experience_years,
    "education": ", ".join(metadata.education),
    "skills": ", ".join(metadata.skills[:12]),
    "resume_path": metadata.resume_path,
}])
"""
        ),
        markdown(
            """
## 4. Build the reproducible vector index

The offline backend uses normalized word and bigram hashing vectors with the same
vector-store interface as the production Chroma path. This makes the experiment
fast and deterministic while preserving the full processing and retrieval flow.
"""
        ),
        code(
            """
rag = ResumeRAG.offline(
    resumes_dir=ROOT / "data" / "resumes",
    vector_db_path=ROOT / "data" / "notebook_vector_db",
    manifest_path=ROOT / "data" / "notebook_candidate_metadata.json",
)
build_stats = rag.build_index(reset=True)
pd.DataFrame([build_stats]).T.rename(columns={0: "value"})
"""
        ),
        markdown("## 5. Semantic retrieval example"),
        code(
            """
query = "Python machine learning engineer with production MLOps and AWS experience"
semantic_results = rag.semantic_search(query, top_k=8)
pd.DataFrame([
    {
        "candidate": row["metadata"]["candidate_name"],
        "section": row["metadata"]["section"],
        "similarity": round(row["similarity"], 3),
        "excerpt": row["document"].replace("\\n", " ")[:110] + "...",
    }
    for row in semantic_results
])
"""
        ),
        markdown(
            """
## 6. Hybrid job matching

Hybrid scoring combines candidate-level semantic relevance, critical-skill
coverage, overall experience fit, and education fit. The result also records the
sections that supplied the strongest evidence.
"""
        ),
        code(
            """
job_text = (ROOT / "data" / "job_descriptions" / "senior_data_engineer.txt").read_text()
match_result = JobMatcher(rag).match(job_text, top_k=10, enforce_must_have=False)
pd.DataFrame([
    {
        "rank": rank,
        "candidate": row["candidate_name"],
        "score": row["match_score"],
        "years": row["experience_years"],
        "matched_skills": ", ".join(row["matched_skills"][:8]),
        "evidence_sections": ", ".join(row["matched_sections"]),
    }
    for rank, row in enumerate(match_result["top_matches"], start=1)
])
"""
        ),
        markdown(
            """
## 7. Retrieval accuracy and latency

Six job descriptions are evaluated against manually specified relevant resume
sets. Semantic-only retrieval is compared with hybrid ranking using Precision@5,
Recall@10, MRR, nDCG@10, mean latency, and p95 latency.
"""
        ),
        code(
            """
metrics = evaluate(ROOT, offline=True, rebuild=False)
save_outputs(ROOT, metrics)
metrics_df = (
    pd.DataFrame(metrics["summary"])
    .T.reset_index(names="mode")
)
metrics_df
"""
        ),
        code(
            """
quality_columns = ["precision_at_5", "recall_at_10", "mrr", "ndcg_at_10"]
ax = metrics_df.set_index("mode")[quality_columns].plot(kind="bar", figsize=(9, 4.5))
ax.set_title("Retrieval quality: semantic-only vs hybrid")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", alpha=0.25)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
"""
        ),
        code(
            """
latency_columns = ["mean_latency_ms", "p95_latency_ms"]
ax = metrics_df.set_index("mode")[latency_columns].plot(kind="bar", figsize=(8, 4.2))
ax.set_title("End-to-end retrieval latency")
ax.set_ylabel("Milliseconds")
ax.grid(axis="y", alpha=0.25)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
"""
        ),
        markdown("## 8. Per-job analysis"),
        code(
            """
per_query = pd.DataFrame(metrics["per_query"])
per_query[
    ["mode", "job_description", "precision_at_5", "recall_at_10", "mrr", "ndcg_at_10", "latency_ms"]
].round(3)
"""
        ),
        markdown(
            """
## Conclusions

- Section-aware chunks make evidence easier to explain because matches can cite
  Skills, Experience, Projects, and Education independently.
- The hybrid ranker improves broad top-10 recall and nDCG on this synthetic set by
  rewarding critical-skill coverage while retaining semantic evidence.
- Must-have filtering is applied after retrieval, which keeps the retrieval stage
  observable and reports how many otherwise relevant candidates were excluded.
- The offline measurements are reproducible development metrics. The production
  Hugging Face + Chroma path should be re-evaluated on the evaluator's machine,
  because model download time and hardware affect latency.
"""
        ),
    ]
    return nb


def main() -> None:
    notebook = build()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, OUTPUT)
    client = NotebookClient(notebook, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbf.write(notebook, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
