# Demo Video Flow

The included video is intentionally silent and styled as a natural Windows/VS Code screen recording rather than a slide presentation.

1. Open the project in VS Code and briefly inspect the repository tree.
2. Open `resume_rag.py` and show the section-aware chunker, SentenceTransformer embedder, and Chroma vector-store adapter.
3. Open `job_matcher.py` and show hybrid scoring plus must-have filtering.
4. Run the offline index build and show 36 resumes and 252 chunks indexed.
5. Run the senior machine-learning job match and inspect the generated JSON.
6. Run `evaluate.py --offline` and show quality and latency metrics.
7. Open the executed Jupyter notebook and review the comparison chart.
8. Run `python -m pytest` and show 16 passing tests.
9. Finish on the README deliverables checklist.

The offline mode is used only so the recorded demonstration is reproducible without an internet connection. The production code path uses Hugging Face SentenceTransformers and ChromaDB.
