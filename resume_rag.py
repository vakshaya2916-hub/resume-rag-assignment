"""Resume retrieval-augmented generation (RAG) indexing pipeline.

This module implements the Milestone 2 document pipeline:

* load PDF, DOCX, and TXT resumes through the Milestone 1 ``fs_tools`` module;
* split resumes into section-aware chunks that preserve headings;
* extract candidate metadata for filtering and result explanations;
* generate embeddings with a Hugging Face SentenceTransformer;
* persist vectors and metadata in ChromaDB;
* provide a deterministic local backend for tests and offline demonstrations.

The production path is ``SentenceTransformerEmbedder`` + ``ChromaVectorStore``.
The local hashing backend is deliberately explicit and is intended only for
repeatable tests, classroom demos, and environments without model downloads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from fs_tools import list_files, read_file, write_file

SUPPORTED_RESUME_EXTENSIONS = {".pdf", ".docx", ".txt"}
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "resume_chunks"
DEFAULT_EMBEDDING_DIMENSION = 384


# Canonical skill names mapped to spelling and phrase variants that may occur in
# resumes and job descriptions. The same taxonomy is shared by metadata
# extraction and the hybrid matcher to keep behavior deterministic and auditable.
SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "Python": ("python",),
    "Java": ("java",),
    "C#": ("c#", "c sharp", ".net"),
    "C++": ("c++",),
    "JavaScript": ("javascript", "ecmascript"),
    "TypeScript": ("typescript",),
    "SQL": ("sql", "structured query language"),
    "R": ("r programming", "language r"),
    "Go": ("golang", "go language"),
    "Rust": ("rust programming",),
    "Machine Learning": ("machine learning", "ml models", "predictive modeling"),
    "Deep Learning": ("deep learning", "neural networks"),
    "NLP": ("natural language processing", "nlp"),
    "Computer Vision": ("computer vision", "image recognition"),
    "Generative AI": ("generative ai", "genai", "large language models", "llm"),
    "TensorFlow": ("tensorflow",),
    "PyTorch": ("pytorch",),
    "scikit-learn": ("scikit-learn", "sklearn"),
    "Pandas": ("pandas",),
    "NumPy": ("numpy",),
    "Spark": ("apache spark", "pyspark", "spark"),
    "Airflow": ("apache airflow", "airflow"),
    "dbt": ("dbt", "data build tool"),
    "ETL": ("etl", "extract transform load", "data pipelines"),
    "Data Warehousing": ("data warehouse", "data warehousing"),
    "Snowflake": ("snowflake",),
    "BigQuery": ("bigquery", "google bigquery"),
    "Power BI": ("power bi", "powerbi"),
    "Tableau": ("tableau",),
    "Excel": ("microsoft excel", "excel"),
    "Statistics": ("statistics", "statistical analysis"),
    "Django": ("django",),
    "Flask": ("flask",),
    "FastAPI": ("fastapi", "fast api"),
    "Spring Boot": ("spring boot", "spring framework"),
    "Node.js": ("node.js", "nodejs", "node js"),
    "React": ("react", "react.js", "reactjs"),
    "Angular": ("angular",),
    "Vue.js": ("vue.js", "vuejs", "vue js"),
    "HTML": ("html", "html5"),
    "CSS": ("css", "css3"),
    "REST APIs": ("rest api", "restful api", "rest services"),
    "GraphQL": ("graphql",),
    "Microservices": ("microservices", "microservice architecture"),
    "PostgreSQL": ("postgresql", "postgres"),
    "MySQL": ("mysql",),
    "MongoDB": ("mongodb", "mongo db"),
    "Redis": ("redis",),
    "AWS": ("aws", "amazon web services"),
    "Azure": ("azure", "microsoft azure"),
    "GCP": ("gcp", "google cloud platform", "google cloud"),
    "Docker": ("docker", "containerization"),
    "Kubernetes": ("kubernetes", "k8s"),
    "Terraform": ("terraform", "infrastructure as code"),
    "Ansible": ("ansible",),
    "Linux": ("linux", "unix"),
    "CI/CD": ("ci/cd", "continuous integration", "continuous delivery", "continuous deployment"),
    "Git": ("git", "github", "gitlab"),
    "Jenkins": ("jenkins",),
    "GitHub Actions": ("github actions",),
    "MLOps": ("mlops", "model deployment", "model monitoring"),
    "Monitoring": ("prometheus", "grafana", "observability", "monitoring"),
    "SRE": ("site reliability engineering", "sre"),
    "Cybersecurity": ("cybersecurity", "information security", "infosec"),
    "SIEM": ("siem", "security information and event management"),
    "Splunk": ("splunk",),
    "Incident Response": ("incident response", "security incidents"),
    "Penetration Testing": ("penetration testing", "pentesting", "ethical hacking"),
    "Cloud Security": ("cloud security",),
    "Application Security": ("application security", "appsec"),
    "Risk Management": ("risk management", "risk assessment"),
    "Compliance": ("compliance", "iso 27001", "soc 2", "gdpr"),
    "Selenium": ("selenium",),
    "Playwright": ("playwright",),
    "Cypress": ("cypress",),
    "Pytest": ("pytest",),
    "API Testing": ("api testing", "postman", "rest assured"),
    "Test Automation": ("test automation", "automated testing", "qa automation"),
    "Agile": ("agile", "scrum"),
    "Jira": ("jira",),
    "Product Management": ("product management", "product strategy", "roadmap"),
    "Business Analysis": ("business analysis", "requirements gathering"),
    "UX Design": ("ux design", "user experience", "figma"),
    "Flutter": ("flutter",),
    "React Native": ("react native",),
    "Android": ("android", "kotlin"),
    "iOS": ("ios", "swift"),
}

# Section aliases are normalized to the values used in chunk metadata.
SECTION_ALIASES: dict[str, str] = {
    "summary": "Summary",
    "professional summary": "Summary",
    "profile": "Summary",
    "career summary": "Summary",
    "objective": "Summary",
    "skills": "Skills",
    "technical skills": "Skills",
    "core skills": "Skills",
    "core competencies": "Skills",
    "competencies": "Skills",
    "experience": "Experience",
    "work experience": "Experience",
    "professional experience": "Experience",
    "employment history": "Experience",
    "career history": "Experience",
    "education": "Education",
    "academic background": "Education",
    "qualifications": "Education",
    "projects": "Projects",
    "selected projects": "Projects",
    "key projects": "Projects",
    "certifications": "Certifications",
    "certificates": "Certifications",
    "awards": "Awards",
    "achievements": "Achievements",
    "publications": "Publications",
    "languages": "Languages",
    "contact": "Contact",
    "contact information": "Contact",
}

DEGREE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\b(?:ph\.?d\.?|doctor(?:ate)? of philosophy)\b", "PhD"),
    (r"\b(?:m\.?s\.?|m\.?sc\.?|master(?:'s)?|master of)\b", "Master's"),
    (r"\b(?:m\.?b\.?a\.?)\b", "MBA"),
    (r"\b(?:b\.?s\.?|b\.?sc\.?|bachelor(?:'s)?|bachelor of)\b", "Bachelor's"),
    (r"\b(?:b\.?e\.?|b\.?tech\.?)\b", "Bachelor's"),
    (r"\bassociate(?:'s)?\b", "Associate"),
    (r"\bdiploma\b", "Diploma"),
)


@dataclass(slots=True)
class CandidateMetadata:
    """Structured metadata extracted from one resume."""

    candidate_name: str
    resume_path: str
    skills: list[str] = field(default_factory=list)
    experience_years: float = 0.0
    education: list[str] = field(default_factory=list)
    email: str = ""
    phone: str = ""

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ChunkRecord:
    """A section-preserving document chunk and its searchable metadata."""

    chunk_id: str
    document: str
    metadata: dict[str, Any]


class Embedder(Protocol):
    """Minimal interface shared by production and offline embedders."""

    name: str
    dimension: int

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode document chunks into normalized vectors."""

    def encode_query(self, text: str) -> np.ndarray:
        """Encode one search query into a normalized vector."""


class VectorStore(Protocol):
    """Vector-store contract used by the indexing and retrieval pipeline."""

    def reset(self) -> None:
        """Delete all indexed records."""

    def upsert(
        self,
        *,
        ids: Sequence[str],
        documents: Sequence[str],
        metadatas: Sequence[dict[str, Any]],
        embeddings: np.ndarray,
    ) -> None:
        """Insert new records or update records with matching IDs."""

    def query(
        self,
        query_embedding: np.ndarray,
        *,
        n_results: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return nearest records sorted by similarity descending."""

    def count(self) -> int:
        """Return number of stored chunks."""


def _normalized_phrase(value: str) -> str:
    value = value.strip().lower().rstrip(":")
    value = re.sub(r"[^a-z0-9+#./ ]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _contains_alias(text_lower: str, alias: str) -> bool:
    """Return whether an alias occurs as a phrase rather than a substring."""

    escaped = re.escape(alias.lower())
    # Alphanumeric boundaries prevent matching Java inside JavaScript. Special
    # tokens such as C++, C#, and CI/CD still work because only the ends are
    # guarded when they are alphanumeric.
    left = r"(?<![a-z0-9])" if alias[0].isalnum() else ""
    right = r"(?![a-z0-9])" if alias[-1].isalnum() else ""
    return re.search(left + escaped + right, text_lower, flags=re.IGNORECASE) is not None


def extract_skills(text: str) -> list[str]:
    """Extract canonical skills using the shared alias taxonomy."""

    lowered = text.lower()
    matched: list[str] = []
    for canonical, aliases in SKILL_ALIASES.items():
        if any(_contains_alias(lowered, alias) for alias in aliases):
            matched.append(canonical)
    return sorted(matched, key=str.lower)


def _extract_name(text: str, fallback_path: Path) -> str:
    """Select a likely candidate name from the opening lines."""

    blocked = {
        "resume",
        "curriculum vitae",
        "contact",
        "professional summary",
        "summary",
        "profile",
    }
    for raw_line in text.splitlines()[:12]:
        line = re.sub(r"\s+", " ", raw_line).strip(" |-•\t")
        normalized = _normalized_phrase(line)
        if not line or normalized in blocked:
            continue
        if "@" in line or re.search(r"\+?\d[\d\s().-]{7,}", line):
            continue
        if len(line) > 60 or any(char.isdigit() for char in line):
            continue
        words = [part for part in re.split(r"\s+", line) if part]
        if 2 <= len(words) <= 5 and all(re.search(r"[A-Za-z]", word) for word in words):
            return line.title() if line.isupper() else line

    stem = re.sub(r"[_-]+", " ", fallback_path.stem)
    stem = re.sub(r"\b(?:resume|cv)\b", "", stem, flags=re.IGNORECASE).strip()
    return stem.title() or "Unknown Candidate"


def _extract_experience_years(text: str) -> float:
    """Estimate years of experience from explicit statements or date ranges."""

    explicit_patterns = (
        r"\b(\d{1,2}(?:\.\d)?)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:professional\s+)?experience\b",
        r"\bexperience\s*[:=-]?\s*(\d{1,2}(?:\.\d)?)\+?\s*(?:years?|yrs?)\b",
        r"\bover\s+(\d{1,2}(?:\.\d)?)\s*(?:years?|yrs?)\b",
    )
    values: list[float] = []
    for pattern in explicit_patterns:
        values.extend(float(match) for match in re.findall(pattern, text, flags=re.IGNORECASE))
    if values:
        return min(max(values), 45.0)

    # Conservative date-range fallback. Overlapping ranges are not summed; the
    # earliest start and latest end provide an upper-bound approximation.
    current_year = 2026
    ranges = re.findall(
        r"\b(19\d{2}|20\d{2})\s*(?:-|–|—|to)\s*(present|current|19\d{2}|20\d{2})\b",
        text,
        flags=re.IGNORECASE,
    )
    spans: list[tuple[int, int]] = []
    for start_raw, end_raw in ranges:
        start = int(start_raw)
        end = current_year if end_raw.lower() in {"present", "current"} else int(end_raw)
        if 0 <= end - start <= 45:
            spans.append((start, end))
    if not spans:
        return 0.0
    return float(min(max(end for _, end in spans) - min(start for start, _ in spans), 45))


def _extract_education(text: str) -> list[str]:
    found: list[str] = []
    lowered = text.lower()
    for pattern, label in DEGREE_PATTERNS:
        if re.search(pattern, lowered, flags=re.IGNORECASE) and label not in found:
            found.append(label)
    return found


def extract_candidate_metadata(text: str, resume_path: str | Path) -> CandidateMetadata:
    """Extract name, skills, experience, education, and contact fields."""

    path = Path(resume_path)
    email_match = re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", text, flags=re.IGNORECASE)
    phone_match = re.search(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}", text)
    return CandidateMetadata(
        candidate_name=_extract_name(text, path),
        resume_path=path.as_posix(),
        skills=extract_skills(text),
        experience_years=_extract_experience_years(text),
        education=_extract_education(text),
        email=email_match.group(0) if email_match else "",
        phone=phone_match.group(0) if phone_match else "",
    )


class SectionAwareChunker:
    """Split resumes while retaining semantic section boundaries."""

    def __init__(self, target_words: int = 145, overlap_words: int = 24) -> None:
        if target_words < 40:
            raise ValueError("target_words must be at least 40")
        if overlap_words < 0 or overlap_words >= target_words:
            raise ValueError("overlap_words must be between 0 and target_words - 1")
        self.target_words = target_words
        self.overlap_words = overlap_words

    @staticmethod
    def _heading_for_line(line: str) -> str | None:
        cleaned = line.strip().strip("|•-—–").strip()
        if not cleaned or len(cleaned) > 52:
            return None
        normalized = _normalized_phrase(cleaned)
        if normalized in SECTION_ALIASES:
            return SECTION_ALIASES[normalized]
        if cleaned.endswith(":") and normalized in SECTION_ALIASES:
            return SECTION_ALIASES[normalized]
        # A short all-caps heading is useful even when it is not in the alias map.
        words = normalized.split()
        if cleaned.upper() == cleaned and 1 <= len(words) <= 4 and any(c.isalpha() for c in cleaned):
            return " ".join(word.capitalize() for word in words)
        return None

    def split_sections(self, text: str) -> list[tuple[str, str]]:
        """Return ordered ``(section_name, body)`` pairs."""

        sections: list[tuple[str, list[str]]] = []
        current_name = "Profile"
        current_lines: list[str] = []

        def flush() -> None:
            nonlocal current_lines
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_name, current_lines.copy()))
            current_lines = []

        for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            line = raw_line.strip()
            heading = self._heading_for_line(line)
            if heading:
                flush()
                current_name = heading
            else:
                current_lines.append(line)
        flush()

        if not sections and text.strip():
            return [("Profile", text.strip())]
        return [(name, "\n".join(lines).strip()) for name, lines in sections]

    @staticmethod
    def _units(body: str) -> list[str]:
        """Create paragraph/bullet units that should stay together when possible."""

        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
        if len(paragraphs) == 1:
            # PDF extraction commonly removes blank lines. Treat each meaningful
            # line as a unit but join very short neighboring lines later.
            paragraphs = [line.strip() for line in body.splitlines() if line.strip()]
        return paragraphs

    def _split_oversized_unit(self, unit: str) -> list[str]:
        words = unit.split()
        if len(words) <= self.target_words:
            return [unit]
        step = self.target_words - self.overlap_words
        return [" ".join(words[start : start + self.target_words]) for start in range(0, len(words), step)]

    def _chunk_body(self, body: str) -> list[str]:
        units: list[str] = []
        for unit in self._units(body):
            units.extend(self._split_oversized_unit(unit))

        chunks: list[str] = []
        current: list[str] = []
        current_words = 0
        for unit in units:
            unit_words = len(unit.split())
            if current and current_words + unit_words > self.target_words:
                chunks.append("\n".join(current).strip())
                # Word overlap is taken from the prior chunk so adjacent chunks
                # retain context without breaking section identity.
                overlap = " ".join(chunks[-1].split()[-self.overlap_words :]) if self.overlap_words else ""
                current = [overlap] if overlap else []
                current_words = len(overlap.split())
            current.append(unit)
            current_words += unit_words
        if current:
            chunks.append("\n".join(current).strip())
        return [chunk for chunk in chunks if chunk]

    def chunk_resume(self, text: str, candidate: CandidateMetadata) -> list[ChunkRecord]:
        """Create searchable chunks with candidate and section metadata."""

        chunks: list[ChunkRecord] = []
        global_index = 0
        for section_name, body in self.split_sections(text):
            for section_index, body_chunk in enumerate(self._chunk_body(body)):
                document = f"{section_name}\n{body_chunk}".strip()
                digest = hashlib.sha1(
                    f"{candidate.resume_path}|{section_name}|{section_index}|{document}".encode("utf-8")
                ).hexdigest()[:24]
                metadata: dict[str, Any] = {
                    "candidate_name": candidate.candidate_name,
                    "resume_path": candidate.resume_path,
                    "section": section_name,
                    "chunk_index": global_index,
                    "section_chunk_index": section_index,
                    "word_count": len(document.split()),
                    "experience_years": float(candidate.experience_years),
                    "education": candidate.education,
                    "skills": candidate.skills,
                    # CSV mirrors arrays for compatibility with older Chroma
                    # releases and for easy inspection in exported JSON.
                    "skills_csv": ", ".join(candidate.skills),
                    "education_csv": ", ".join(candidate.education),
                }
                chunks.append(ChunkRecord(digest, document, metadata))
                global_index += 1
        return chunks


class SentenceTransformerEmbedder:
    """Production embedder backed by a Hugging Face SentenceTransformer."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise RuntimeError(
                "sentence-transformers is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self.name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        dimension = self._model.get_sentence_embedding_dimension()
        if dimension is None:
            raise RuntimeError(f"Could not determine embedding dimension for {model_name}")
        self.dimension = int(dimension)

    @staticmethod
    def _as_float_array(values: Any) -> np.ndarray:
        array = np.asarray(values, dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        return array

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        method = getattr(self._model, "encode_document", self._model.encode)
        return self._as_float_array(
            method(list(texts), normalize_embeddings=True, show_progress_bar=False)
        )

    def encode_query(self, text: str) -> np.ndarray:
        method = getattr(self._model, "encode_query", self._model.encode)
        array = self._as_float_array(method([text], normalize_embeddings=True, show_progress_bar=False))
        return array[0]


class DeterministicHashEmbedder:
    """Dependency-light embedding substitute for tests and offline demos.

    This class is not presented as a replacement for a trained semantic model.
    It creates normalized word/bigram hashing vectors so all tests and the demo
    remain deterministic on machines that cannot download a model.
    """

    def __init__(self, dimension: int = DEFAULT_EMBEDDING_DIMENSION) -> None:
        self.name = "offline-hashing-word-bigram"
        self.dimension = dimension
        self._vectorizer = HashingVectorizer(
            n_features=dimension,
            alternate_sign=False,
            analyzer="word",
            ngram_range=(1, 2),
            lowercase=True,
            norm="l2",
            stop_words="english",
        )

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._vectorizer.transform(list(texts)).toarray().astype(np.float32)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_documents([text])[0]


def _metadata_for_chroma(metadata: dict[str, Any]) -> dict[str, Any]:
    """Convert metadata to scalar/array values supported by modern Chroma."""

    converted: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            converted[key] = value
        elif isinstance(value, list):
            if value:
                converted[key] = [str(item) for item in value]
        else:
            converted[key] = str(value)
    return converted


class ChromaVectorStore:
    """Persistent ChromaDB adapter used by the production RAG path."""

    def __init__(self, path: str | Path, collection_name: str = DEFAULT_COLLECTION_NAME) -> None:
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise RuntimeError("chromadb is not installed. Run: pip install -r requirements.txt") from exc

        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.path))
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Any:
        # ``hnsw:space`` is supported by classic/local Chroma releases. A
        # compatibility fallback keeps the project usable if collection
        # configuration moves to a newer argument in a future SDK.
        try:
            return self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine", "project": "resume-rag"},
            )
        except Exception:
            return self._client.get_or_create_collection(name=self.collection_name)

    def reset(self) -> None:
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._get_or_create_collection()

    def upsert(
        self,
        *,
        ids: Sequence[str],
        documents: Sequence[str],
        metadatas: Sequence[dict[str, Any]],
        embeddings: np.ndarray,
    ) -> None:
        if not ids:
            return
        self._collection.upsert(
            ids=list(ids),
            documents=list(documents),
            metadatas=[_metadata_for_chroma(item) for item in metadatas],
            embeddings=np.asarray(embeddings, dtype=np.float32).tolist(),
        )

    def query(
        self,
        query_embedding: np.ndarray,
        *,
        n_results: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if self.count() == 0:
            return []
        kwargs: dict[str, Any] = {
            "query_embeddings": [np.asarray(query_embedding, dtype=np.float32).tolist()],
            "n_results": min(max(1, n_results), self.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        result = self._collection.query(**kwargs)
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        rows: list[dict[str, Any]] = []
        for record_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
            # With cosine space Chroma returns cosine distance, so similarity is
            # 1 - distance. Clamp to keep scoring stable across implementations.
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            rows.append(
                {
                    "id": record_id,
                    "document": document or "",
                    "metadata": metadata or {},
                    "distance": float(distance),
                    "similarity": similarity,
                }
            )
        return rows

    def count(self) -> int:
        return int(self._collection.count())


class LocalVectorStore:
    """Small JSON-backed cosine store used for deterministic offline execution."""

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        self.filepath = path if path.suffix == ".json" else path / "local_vectors.json"
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.filepath.exists():
            return
        payload = json.loads(self.filepath.read_text(encoding="utf-8"))
        self._records = {record["id"]: record for record in payload.get("records", [])}

    def _save(self) -> None:
        payload = {"version": 1, "records": list(self._records.values())}
        temp = self.filepath.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temp.replace(self.filepath)

    def reset(self) -> None:
        self._records.clear()
        if self.filepath.exists():
            self.filepath.unlink()

    def upsert(
        self,
        *,
        ids: Sequence[str],
        documents: Sequence[str],
        metadatas: Sequence[dict[str, Any]],
        embeddings: np.ndarray,
    ) -> None:
        for record_id, document, metadata, embedding in zip(ids, documents, metadatas, embeddings):
            self._records[record_id] = {
                "id": record_id,
                "document": document,
                "metadata": metadata,
                "embedding": np.asarray(embedding, dtype=np.float32).tolist(),
            }
        self._save()

    @staticmethod
    def _matches_where(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
        if not where:
            return True
        for key, expected in where.items():
            actual = metadata.get(key)
            if isinstance(expected, dict):
                for operator, value in expected.items():
                    if operator == "$gte" and not (float(actual or 0) >= float(value)):
                        return False
                    if operator == "$lte" and not (float(actual or 0) <= float(value)):
                        return False
                    if operator == "$eq" and actual != value:
                        return False
                    if operator == "$contains" and value not in (actual or []):
                        return False
            elif actual != expected:
                return False
        return True

    def query(
        self,
        query_embedding: np.ndarray,
        *,
        n_results: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        query = np.asarray(query_embedding, dtype=np.float32)
        query_norm = float(np.linalg.norm(query))
        rows: list[dict[str, Any]] = []
        for record in self._records.values():
            metadata = record["metadata"]
            if not self._matches_where(metadata, where):
                continue
            vector = np.asarray(record["embedding"], dtype=np.float32)
            denominator = query_norm * float(np.linalg.norm(vector))
            similarity = float(np.dot(query, vector) / denominator) if denominator else 0.0
            similarity = max(0.0, min(1.0, similarity))
            rows.append(
                {
                    "id": record["id"],
                    "document": record["document"],
                    "metadata": metadata,
                    "distance": 1.0 - similarity,
                    "similarity": similarity,
                }
            )
        rows.sort(key=lambda row: (-row["similarity"], row["id"]))
        return rows[: max(1, n_results)]

    def count(self) -> int:
        return len(self._records)


def build_embedder(provider: str, model_name: str = DEFAULT_MODEL_NAME) -> Embedder:
    provider = provider.lower().strip()
    if provider in {"sentence-transformers", "sentence_transformer", "hf", "huggingface"}:
        return SentenceTransformerEmbedder(model_name=model_name)
    if provider in {"hash", "offline", "local"}:
        return DeterministicHashEmbedder()
    raise ValueError(f"Unknown embedder provider: {provider}")


def build_vector_store(
    backend: str,
    path: str | Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> VectorStore:
    backend = backend.lower().strip()
    if backend == "chroma":
        return ChromaVectorStore(path, collection_name)
    if backend in {"local", "json", "offline"}:
        return LocalVectorStore(path)
    raise ValueError(f"Unknown vector-store backend: {backend}")


class ResumeRAG:
    """Orchestrate resume loading, metadata extraction, chunking, and indexing."""

    def __init__(
        self,
        resumes_dir: str | Path = "data/resumes",
        vector_db_path: str | Path = "data/chroma_db",
        *,
        backend: str = "chroma",
        embedder_provider: str = "sentence-transformers",
        model_name: str = DEFAULT_MODEL_NAME,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        manifest_path: str | Path = "data/candidate_metadata.json",
        chunker: SectionAwareChunker | None = None,
    ) -> None:
        self.resumes_dir = Path(resumes_dir)
        self.vector_db_path = Path(vector_db_path)
        self.backend = backend
        self.embedder_provider = embedder_provider
        self.model_name = model_name
        self.collection_name = collection_name
        self.manifest_path = Path(manifest_path)
        self.chunker = chunker or SectionAwareChunker()
        self.embedder = build_embedder(embedder_provider, model_name)
        self.store = build_vector_store(backend, vector_db_path, collection_name)

    @classmethod
    def offline(
        cls,
        resumes_dir: str | Path = "data/resumes",
        vector_db_path: str | Path = "data/offline_vector_db",
        **kwargs: Any,
    ) -> "ResumeRAG":
        return cls(
            resumes_dir=resumes_dir,
            vector_db_path=vector_db_path,
            backend="local",
            embedder_provider="hash",
            **kwargs,
        )

    def _resume_files(self) -> list[Path]:
        listing = list_files(str(self.resumes_dir))
        files: list[Path] = []
        for item in listing:
            if not item.get("success", False):
                message = item.get("error", {}).get("message", "Unable to list resume directory")
                raise FileNotFoundError(message)
            if item.get("extension", "").lower() in SUPPORTED_RESUME_EXTENSIONS:
                files.append(Path(item["path"]))
        return sorted(files, key=lambda path: path.name.lower())

    def build_index(self, *, reset: bool = False, batch_size: int = 64) -> dict[str, Any]:
        """Read every resume, create embeddings, and upsert chunks."""

        started = time.perf_counter()
        if reset:
            self.store.reset()

        all_chunks: list[ChunkRecord] = []
        candidates: list[CandidateMetadata] = []
        errors: list[dict[str, str]] = []
        files = self._resume_files()

        for path in files:
            result = read_file(str(path))
            if not result.get("success"):
                errors.append(
                    {
                        "path": path.as_posix(),
                        "error": result.get("error", {}).get("message", "Unknown read error"),
                    }
                )
                continue
            content = result.get("content", "")
            if not content.strip():
                errors.append({"path": path.as_posix(), "error": "No extractable text"})
                continue

            # Store a project-relative path whenever possible, which keeps
            # generated output portable across Windows, macOS, and Linux.
            try:
                portable_path = path.resolve().relative_to(Path.cwd().resolve()).as_posix()
            except ValueError:
                portable_path = path.as_posix()
            candidate = extract_candidate_metadata(content, portable_path)
            candidates.append(candidate)
            all_chunks.extend(self.chunker.chunk_resume(content, candidate))

        for start in range(0, len(all_chunks), batch_size):
            batch = all_chunks[start : start + batch_size]
            embeddings = self.embedder.encode_documents([chunk.document for chunk in batch])
            self.store.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                documents=[chunk.document for chunk in batch],
                metadatas=[chunk.metadata for chunk in batch],
                embeddings=embeddings,
            )

        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "backend": self.backend,
            "embedder": self.embedder.name,
            "embedding_dimension": self.embedder.dimension,
            "resume_count": len(candidates),
            "chunk_count": len(all_chunks),
            "candidates": [candidate.as_json() for candidate in candidates],
            "errors": errors,
        }
        write_result = write_file(str(self.manifest_path), json.dumps(manifest, indent=2, ensure_ascii=False))
        if not write_result.get("success"):
            errors.append(
                {
                    "path": self.manifest_path.as_posix(),
                    "error": write_result.get("error", {}).get("message", "Manifest write failed"),
                }
            )

        elapsed_ms = (time.perf_counter() - started) * 1000
        return {
            "success": not errors,
            "resumes_discovered": len(files),
            "resumes_indexed": len(candidates),
            "chunks_indexed": len(all_chunks),
            "vector_count": self.store.count(),
            "backend": self.backend,
            "embedder": self.embedder.name,
            "embedding_dimension": self.embedder.dimension,
            "build_time_ms": round(elapsed_ms, 2),
            "manifest_path": self.manifest_path.as_posix(),
            "errors": errors,
        }

    def semantic_search(
        self,
        query: str,
        *,
        top_k: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("query must not be empty")
        embedding = self.embedder.encode_query(query)
        return self.store.query(embedding, n_results=top_k, where=where)

    def inspect_resume(self, filepath: str | Path) -> dict[str, Any]:
        result = read_file(str(filepath))
        if not result.get("success"):
            return result
        metadata = extract_candidate_metadata(result["content"], filepath)
        chunks = self.chunker.chunk_resume(result["content"], metadata)
        return {
            "success": True,
            "metadata": metadata.as_json(),
            "sections": self.chunker.split_sections(result["content"]),
            "chunks": [asdict(chunk) for chunk in chunks],
        }


def _project_defaults() -> tuple[Path, Path, Path]:
    root = Path(__file__).resolve().parent
    return root / "data" / "resumes", root / "data" / "chroma_db", root / "data" / "candidate_metadata.json"


def _make_rag_from_args(args: argparse.Namespace) -> ResumeRAG:
    resumes_default, vector_default, manifest_default = _project_defaults()
    resumes_dir = Path(args.resumes_dir or resumes_default)
    if args.offline:
        vector_path = Path(args.vector_db or (Path(__file__).resolve().parent / "data" / "offline_vector_db"))
        return ResumeRAG.offline(
            resumes_dir=resumes_dir,
            vector_db_path=vector_path,
            manifest_path=Path(args.manifest or manifest_default),
        )
    return ResumeRAG(
        resumes_dir=resumes_dir,
        vector_db_path=Path(args.vector_db or vector_default),
        backend=args.backend,
        embedder_provider=args.embedder,
        model_name=args.model,
        manifest_path=Path(args.manifest or manifest_default),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Index and search resume documents with RAG.")
    parser.add_argument("--resumes-dir", help="Directory containing PDF, DOCX, and TXT resumes.")
    parser.add_argument("--vector-db", help="Directory for ChromaDB or offline vector data.")
    parser.add_argument("--manifest", help="Path for extracted candidate metadata JSON.")
    parser.add_argument("--backend", choices=["chroma", "local"], default="chroma")
    parser.add_argument(
        "--embedder",
        choices=["sentence-transformers", "hash"],
        default="sentence-transformers",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use deterministic hashing embeddings and a local JSON vector store.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="Build or update the vector index.")
    build.add_argument("--reset", action="store_true", help="Clear the index before building.")

    search = subparsers.add_parser("search", help="Run semantic search over resume chunks.")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=10)
    search.add_argument("--min-years", type=float)

    inspect = subparsers.add_parser("inspect", help="Show extracted metadata and chunks for one resume.")
    inspect.add_argument("filepath")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rag = _make_rag_from_args(args)
        if args.command == "build":
            payload = rag.build_index(reset=args.reset)
        elif args.command == "search":
            where = {"experience_years": {"$gte": args.min_years}} if args.min_years is not None else None
            payload = {
                "query": args.query,
                "results": rag.semantic_search(args.query, top_k=args.top_k, where=where),
            }
        else:
            payload = rag.inspect_resume(args.filepath)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if payload.get("success", True) else 1
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
