# Assignment Requirement Mapping

| Assignment requirement | Implementation |
|---|---|
| Load Milestone 1 resume files | `resume_rag.py` imports and uses `list_files()` and `read_file()` from `fs_tools.py`. |
| Preserve resume sections while chunking | `SectionAwareChunker` identifies Summary, Skills, Experience, Education, Projects, Certifications, and other headings before bounded word chunking with overlap. |
| Generate embeddings | `SentenceTransformerEmbedder` uses `sentence-transformers/all-MiniLM-L6-v2`; `DeterministicHashEmbedder` is an explicitly labeled offline test/demo substitute. |
| Store in vector database | `ChromaVectorStore` uses `chromadb.PersistentClient`, collection upserts, query embeddings, distances, documents, and metadata. |
| Extract Name, Skills, Experience Years, Education | `extract_candidate_metadata()` returns `CandidateMetadata`; the values are stored on every chunk and in `data/candidate_metadata.json`. |
| Accept a job description and embed it | `JobMatcher.match()` calls the same embedding interface through `ResumeRAG.semantic_search()`. |
| Retrieve top-K similar resumes, K=10 | `job_matcher.py --top-k 10`; chunk matches are aggregated to unique candidates. |
| Hybrid search | Candidate scoring combines semantic relevance, critical-skill coverage, lexical overlap, experience fit, and education fit. |
| Score 0-100 | `match_score` is clamped to an integer from 0 to 100; component scores are included under `score_breakdown`. |
| Explain matched sections | Each result contains `matched_sections`, `relevant_excerpts`, and a plain-English `reasoning` field. |
| Must-have filtering | `extract_job_requirements()` identifies required skills, minimum experience, and education; candidates can be filtered before final output. |
| Required JSON format | Output contains `job_description` and `top_matches`, with candidate name, resume path, match score, matched skills, excerpts, and reasoning. |
| 30+ resumes | `data/resumes/` contains 36 fictional resumes: 12 PDF, 12 DOCX, and 12 TXT. |
| 5+ job descriptions | `data/job_descriptions/` contains six job descriptions. |
| Jupyter experimentation | `notebooks/resume_rag_experiments.ipynb` is pre-executed and compares semantic-only and hybrid retrieval. |
| Accuracy and latency metrics | `evaluate.py` calculates Precision@5, Recall@10, MRR, nDCG@10, mean latency, and p95 latency. Outputs are stored in `outputs/`. |
| Demo video | `demo/resume_rag_natural_screen_recording.mp4` is a silent, screen-recording-style walkthrough lasting between three and four minutes. |
| Documentation and tests | `README.md`, docstrings, command scripts, and 16 passing pytest tests are included. |
