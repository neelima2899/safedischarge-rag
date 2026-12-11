"""Days 4-7: retrieval with two refusal gates.

Gate 1 (similarity): the best chunk must be similar enough to the question.
Gate 2 (term coverage): the question's key terms must actually appear in the
retrieved text. Gate 2 catches questions like "Can I drink alcohol with
furosemide?" where the drug name matches strongly but the sources say nothing
about alcohol.

Backends:
  - "embedding": sentence-transformers + FAISS (install from requirements.txt)
  - "tfidf": scikit-learn, used automatically if the embedding stack is missing
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.ingest import ClinicalChunk

# Words that carry no meaning for coverage: question words, filler, and generic
# care words that appear in almost every question.
_STOPWORDS = set(
    """a an the and or but if of to in on at for with by from as is are was were be been
    am do does did can could should would will shall may might must i me my mine we our you your
    it its this that these those what when where which who whom why how much many any some
    there here about into than then so too very just also not no yes ok okay please
    take taking took get got have has had need want know tell say said ok
    medicine medicines medication medications med meds pill pills drug drugs doctor
    day days daily time times""".split()
)

DEFAULT_THRESHOLDS = {"embedding": 0.35, "tfidf": 0.10}
DEFAULT_MIN_COVERAGE = 0.5


def _stem(word: str) -> str:
    if word.endswith("ies") and len(word) >= 6:
        return word[:-3] + "y"  # allergies -> allergy
    for suffix in ("ing", "es", "s", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


# Everyday words patients use -> the word discharge notes tend to use.
_SYNONYMS = {"below": "low", "under": "low", "above": "high", "over": "high", "appointment": "visit"}

# Plain-language names for each section, indexed with the chunk text so that
# "side effects?" or "when is my appointment?" find the right section.
SECTION_ALIASES = {
    "medications": "medications medicines prescriptions",
    "allergies": "allergies allergic reactions",
    "dosage_instructions": "how to take dosage dose instructions",
    "warning_signs": "warning signs side effects when to call emergency",
    "follow_up": "follow up appointments visits next steps",
    "general": "",
}


def key_terms(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", re.sub(r"[-_]", " ", text.lower()))
    return {_stem(_SYNONYMS.get(w, w)) for w in words if w not in _STOPWORDS and len(w) > 2}


@dataclass
class Hit:
    chunk: ClinicalChunk
    score: float


@dataclass
class RetrievalResult:
    question: str
    hits: list[Hit]
    refused: bool
    reason: str = ""
    coverage: float = 1.0
    missing_terms: list[str] = field(default_factory=list)


def load_chunks(path: Path = Path("data/processed/chunks.jsonl")) -> list[ClinicalChunk]:
    with path.open(encoding="utf-8") as f:
        return [ClinicalChunk(**json.loads(line)) for line in f if line.strip()]


class Retriever:
    def __init__(
        self,
        chunks: list[ClinicalChunk],
        backend: str = "auto",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        if not chunks:
            raise ValueError("No chunks to index. Run `python -m src.ingest` first.")
        self.chunks = chunks
        # Index the section label with the text so "side effects?" finds warning_signs.
        self._docs = [f"{SECTION_ALIASES.get(c.section, c.section)}: {c.text}" for c in chunks]
        self.backend = self._pick_backend(backend)
        if self.backend == "embedding":
            self._build_embedding_index(model_name)
        else:
            self._build_tfidf_index()

    @staticmethod
    def _pick_backend(backend: str) -> str:
        if backend in {"embedding", "tfidf"}:
            return backend
        try:
            import faiss  # noqa: F401
            import sentence_transformers  # noqa: F401

            return "embedding"
        except ImportError:
            return "tfidf"

    def _build_embedding_index(self, model_name: str) -> None:
        import faiss
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        vectors = self._model.encode(self._docs, normalize_embeddings=True).astype("float32")
        # Inner product on normalized vectors == cosine similarity.
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)

    def _build_tfidf_index(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self._matrix = self._vectorizer.fit_transform(self._docs)

    def search(self, query: str, k: int = 4, source_docs: list[str] | None = None) -> list[Hit]:
        """Top-k chunks. source_docs limits the search to one patient's own papers."""
        n = len(self.chunks)
        if self.backend == "embedding":
            q = self._model.encode([query], normalize_embeddings=True).astype("float32")
            scores, idx = self._index.search(q, n if source_docs else min(k, n))
            pairs = list(zip(idx[0].tolist(), scores[0].tolist()))
        else:
            sims = (self._matrix @ self._vectorizer.transform([query]).T).toarray().ravel()
            pairs = [(int(i), float(sims[i])) for i in sims.argsort()[::-1]]
        allowed = set(source_docs) if source_docs else None
        hits = [
            Hit(self.chunks[i], round(s, 4))
            for i, s in pairs
            if i >= 0 and (allowed is None or self.chunks[i].source_doc in allowed)
        ]
        return hits[:k]

    def retrieve(
        self,
        query: str,
        k: int = 4,
        min_score: float | None = None,
        min_coverage: float = DEFAULT_MIN_COVERAGE,
        source_docs: list[str] | None = None,
    ) -> RetrievalResult:
        threshold = DEFAULT_THRESHOLDS[self.backend] if min_score is None else min_score
        hits = self.search(query, k, source_docs)

        if not hits or hits[0].score < threshold:
            best = hits[0].score if hits else 0.0
            return RetrievalResult(query, hits, True, f"best match {best:.2f} < threshold {threshold:.2f}")

        # Only keep hits reasonably close to the best one.
        hits = [h for h in hits if h.score >= max(threshold, hits[0].score * 0.5)]

        terms = key_terms(query)
        if terms:
            source_terms = set().union(*(key_terms(h.chunk.text + " " + SECTION_ALIASES.get(h.chunk.section, "")) for h in hits))
            missing = sorted(t for t in terms if t not in source_terms)
            coverage = 1 - len(missing) / len(terms)
            if coverage < min_coverage:
                return RetrievalResult(
                    query, hits, True, f"sources don't mention: {', '.join(missing)}", coverage, missing
                )
            return RetrievalResult(query, hits, False, coverage=coverage, missing_terms=missing)
        return RetrievalResult(query, hits, False)
