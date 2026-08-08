# Resume RAG and Hybrid Job Matching Engine

A complete Milestone 2 assignment project that extends the Milestone 1 file tools into a retrieval-augmented resume search and job-matching system.

The project loads PDF, DOCX, and TXT resumes, preserves resume sections during chunking, extracts candidate metadata, creates embeddings, stores vectors in ChromaDB, retrieves relevant resume evidence, applies hybrid semantic and keyword ranking, filters must-have requirements, and returns explainable JSON results.

> **Dataset notice:** all 36 resumes are fictional. Names, emails, telephone numbers, employers, projects, and achievements were generated solely for this assignment.

## Deliverables included

- `resume_rag.py` - document processing, section chunking, metadata extraction, embeddings, and vector storage
- `job_matcher.py` - semantic retrieval, hybrid ranking, 0-100 scoring, reasoning, and filters
- `fs_tools.py` - Milestone 1 PDF, DOCX, and TXT file tools
- `data/resumes/` - 36 fictional resumes: 12 PDF, 12 DOCX, and 12 TXT
- `data/job_descriptions/` - six job descriptions
- `notebooks/resume_rag_experiments.ipynb` - pre-executed analysis notebook
- `evaluate.py` - retrieval accuracy and latency evaluation
- `outputs/performance_metrics.json` and `outputs/retrieval_metrics.csv`
- `tests/` - 16 automated tests
- `demo/resume_rag_natural_screen_recording.mp4` - silent 3-4 minute demo

## Architecture

```text
resumes -> fs_tools -> section-aware chunks -> embeddings -> ChromaDB
                                                        |
job description -> embedding -> nearest chunks --------+
                                                        |
                  candidate aggregation + hybrid scoring
                                                        |
          must-have filtering + excerpts + reasoning -> JSON
```

## Production and offline modes

The graded production path uses:

- Hugging Face `sentence-transformers/all-MiniLM-L6-v2`
- ChromaDB `PersistentClient`

The project also includes an explicitly labeled offline mode using deterministic word/bigram hashing embeddings and a local JSON cosine store. Offline mode exists so the tests, notebook, and demo run without an API key or model download. It does not replace the production embedding implementation.

## Recommended environment

Use Python 3.11 or 3.12. From the project folder:

### Windows Command Prompt

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS or Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first production build downloads the selected SentenceTransformer model. No OpenAI API key is required.

## Quick demonstration without a model download

### Windows

```cmd
run_demo.bat
```

### macOS or Linux

```bash
./run_demo.sh
```

The script builds the offline index, matches a job description, evaluates retrieval, and runs the tests.

## Build the production Chroma index

```bash
python resume_rag.py build --reset
```

Expected behavior:

- discovers 36 resumes
- extracts text through `fs_tools.py`
- creates section-aware chunks
- generates SentenceTransformer embeddings
- persists vectors under `data/chroma_db/`
- writes extracted candidate metadata to `data/candidate_metadata.json`

## Search resume chunks

```bash
python resume_rag.py search "Python machine learning engineer with AWS and MLOps" --top-k 10
```

Filter vector retrieval by experience metadata:

```bash
python resume_rag.py search "cloud platform engineer" --top-k 10 --min-years 5
```

## Run the job matcher

Production mode:

```bash
python job_matcher.py --job data/job_descriptions/senior_machine_learning_engineer.txt --top-k 10 --rebuild --output outputs/ml_matches.json
```

Reproducible offline mode:

```bash
python job_matcher.py --offline --job data/job_descriptions/senior_machine_learning_engineer.txt --top-k 10 --rebuild --output outputs/ml_matches.json
```

Disable strict must-have filtering while still showing failures and score penalties:

```bash
python job_matcher.py --offline --job data/job_descriptions/cloud_devops_engineer.txt --top-k 10 --no-filter
```

Compare semantic-only retrieval:

```bash
python job_matcher.py --offline --job data/job_descriptions/senior_data_engineer.txt --top-k 10 --mode semantic --no-filter
```

## Output format

```json
{
  "job_description": "...",
  "top_matches": [
    {
      "candidate_name": "John Doe",
      "resume_path": "data/resumes/01_john_doe.pdf",
      "match_score": 95,
      "matched_skills": ["Python", "Machine Learning", "MLOps"],
      "relevant_excerpts": ["Experience ..."],
      "reasoning": "Matched critical skills and met the experience minimum..."
    }
  ]
}
```

Additional fields include extracted requirements, matched sections, component scores, candidate-pool size, filtered-candidate count, and retrieval latency.

## Evaluation

Run the reproducible evaluation:

```bash
python evaluate.py --offline --rebuild
```

Run the production embedding and Chroma evaluation:

```bash
python evaluate.py --rebuild
```

Metrics:

- Precision@5
- Recall@10
- Mean Reciprocal Rank
- nDCG@10
- mean end-to-end latency
- p95 end-to-end latency

The checked-in offline results are stored in:

```text
outputs/performance_metrics.json
outputs/retrieval_metrics.csv
```

## Jupyter notebook

```bash
jupyter lab notebooks/resume_rag_experiments.ipynb
```

The notebook is already executed and contains dataset inspection, chunk examples, metadata extraction, semantic retrieval, hybrid ranking, quality charts, latency charts, and conclusions.

## Tests

```bash
python -m pytest
```

The test suite covers file tools, skill extraction, metadata parsing, section preservation, deterministic embeddings, local persistence, end-to-end indexing, requirement parsing, result schema, must-have filtering, dataset size, file readability, gold labels, and metric calculations.

## Regenerate the synthetic dataset

```bash
python generate_dataset.py
```

This recreates the 36 resumes, six job descriptions, dataset manifest, and relevance labels.

## Key design decisions

1. **Section-aware chunks:** a Skills chunk and an Experience chunk can be scored and explained separately.
2. **Shared skill taxonomy:** resume metadata and job requirements use the same canonical names and aliases.
3. **Chunk-to-candidate aggregation:** the vector database retrieves evidence, then the matcher ranks unique candidates rather than duplicate chunks.
4. **Transparent hybrid score:** semantic, keyword, experience, and education components are exposed in every result.
5. **Post-retrieval hard filters:** must-have rules are auditable and the response reports how many candidates were excluded.
6. **Dependency-safe demo:** offline mode exercises the complete pipeline without claiming that hashing vectors are a pretrained semantic model.

## Repository structure

```text
resume_rag_assignment/
├── resume_rag.py
├── job_matcher.py
├── fs_tools.py
├── evaluate.py
├── generate_dataset.py
├── requirements.txt
├── requirements-offline.txt
├── run_demo.bat
├── run_demo.sh
├── data/
│   ├── resumes/                 # 36 files
│   ├── job_descriptions/        # 6 files
│   ├── evaluation/gold_labels.json
│   ├── dataset_manifest.json
│   └── offline_vector_db/
├── notebooks/
│   └── resume_rag_experiments.ipynb
├── outputs/
│   ├── example_match_results.json
│   ├── performance_metrics.json
│   └── retrieval_metrics.csv
├── tests/
├── demo/
│   ├── resume_rag_natural_screen_recording.mp4
│   └── DEMO_SCRIPT.md
└── docs/
    ├── ASSIGNMENT_MAPPING.md
    └── TECHNICAL_DESIGN.md
```

## References

- Chroma documentation: persistent clients, collection upserts, vector queries, and metadata filters
- Sentence Transformers documentation: `SentenceTransformer`, document/query encoding, normalized embeddings, and semantic search
