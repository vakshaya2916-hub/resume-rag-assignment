# Technical Design

## Data flow

```text
PDF / DOCX / TXT resumes
        |
        v
Milestone 1 fs_tools.read_file()
        |
        v
metadata extraction + section detection
        |
        v
bounded section-aware chunks with overlap
        |
        v
SentenceTransformer embeddings
        |
        v
ChromaDB collection: document + vector + metadata
        |
        v
job-description embedding -> nearest chunks
        |
        v
candidate aggregation -> hybrid scoring -> must-have filter
        |
        v
JSON result with scores, skills, excerpts, and reasoning
```

## Chunking strategy

The parser detects common resume headings, normalizes aliases, and keeps each chunk inside one section. The default target is 145 words with 24 words of overlap. Resume identity, section, chunk index, extracted skills, years of experience, and education are attached as metadata.

## Retrieval and ranking

The vector store returns chunk-level nearest neighbors. Results are grouped by resume path. Candidate semantic relevance is a weighted combination of the strongest five chunks, with Experience, Skills, and Projects weighted more heavily than general profile text. Hybrid mode combines:

- 45% normalized semantic evidence
- 38% critical-skill and lexical coverage
- 12% experience fit
- 5% education fit

Must-have requirements are evaluated separately so filtered candidates and failures remain explainable.

## Reproducibility

The production backend is ChromaDB plus a SentenceTransformer. A deterministic hashing embedder and JSON cosine store implement the same interfaces for offline tests, notebook execution, and the included demo. This avoids misrepresenting offline vectors as trained semantic embeddings while keeping every pipeline stage executable.
