"""Retrievers: given a question, return the most relevant chunks.

All retrievers share the same interface, `search(query, k)`, so the evaluation code does
not depend on which one is used:
- BM25Retriever: keyword search (baseline, step 3a);
- EmbeddingRetriever: semantic search with sentence embeddings (step 3b);
- HybridRetriever: both, merged with Reciprocal Rank Fusion (step 3b).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.parquet"

# Small English stopword list: very frequent words that carry no topic information.
STOPWORDS = set(
    """a an and are as at be been but by can could do does for from had has have how if in
    into is it its may might must no not of on or should shall such than that the their them
    then there these they this those to under was were what when where which while who whom
    why will with would""".split()
)
TOKEN = re.compile(r"[a-z0-9]+")

RETRIEVERS = ("bm25", "embeddings", "hybrid")
# Chosen in step 3b on the dev gold set (reports/retrieval/retrieval_comparison.md): best MRR,
# best hit@1 and hit@10; it loses 3 of 43 questions to BM25 at hit@5 (within noise).
DEFAULT_RETRIEVER = "hybrid"


def tokenize(text: str) -> list[str]:
    """Lowercase, split on anything that is not a letter or digit, drop stopwords.

    "ICH E6(R3)" -> ["ich", "e6", "r3"]; "21 CFR Part 11" -> ["21", "cfr", "part", "11"].
    No stemming in the baseline: "records" and "record" are different words.
    """
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def load_chunks(path: Path = CHUNKS_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


class BM25Retriever:
    """Keyword search with BM25 (Okapi), the standard ranking function of search engines.

    A chunk scores high if it contains the query words, especially rare ones (IDF), with
    diminishing returns for repeated words (k1) and a correction for chunk length (b).
    """

    def __init__(self, chunks: pd.DataFrame, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks.reset_index(drop=True)
        self.k1, self.b = k1, b
        # Index the heading too: it often names the topic of the passage.
        corpus = (self.chunks["heading"].fillna("") + " " + self.chunks["text"]).map(tokenize)
        self.index = BM25Okapi(corpus.tolist(), k1=k1, b=b)

    @property
    def name(self) -> str:
        return f"bm25(k1={self.k1},b={self.b})"

    def scores(self, query: str) -> np.ndarray:
        return self.index.get_scores(tokenize(query))

    def search(self, query: str, k: int = 5) -> pd.DataFrame:
        return top_k(self.chunks, self.scores(query), k)


def top_k(chunks: pd.DataFrame, scores: np.ndarray, k: int) -> pd.DataFrame:
    """Return the k best chunks with their score and rank (1 = best)."""
    # Stable sort on -score: ties keep document order, so results are deterministic.
    top = np.argsort(-scores, kind="stable")[:k]
    result = chunks.iloc[top].copy()
    result["score"] = scores[top]
    result["rank"] = np.arange(1, len(top) + 1)
    return result


class EmbeddingRetriever:
    """Semantic search: rank chunks by cosine similarity between question and chunk vectors.

    `embeddings` holds one unit-length vector per chunk (from regqa.embed), so cosine
    similarity is just a dot product. `encode_query` turns the question into a vector of the
    same size; it is passed in (instead of loading the model here) so tests can use a fake.
    """

    def __init__(
        self,
        chunks: pd.DataFrame,
        embeddings: np.ndarray,
        encode_query: Callable[[str], np.ndarray],
        model_name: str = "custom",
    ):
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        self.chunks = chunks.reset_index(drop=True)
        self.embeddings = embeddings
        self.encode_query = encode_query
        self.model_name = model_name

    @property
    def name(self) -> str:
        return f"embeddings({self.model_name})"

    def scores(self, query: str) -> np.ndarray:
        return self.embeddings @ np.asarray(self.encode_query(query), dtype=np.float32)

    def search(self, query: str, k: int = 5) -> pd.DataFrame:
        return top_k(self.chunks, self.scores(query), k)

    @classmethod
    def from_cache(cls, chunks: pd.DataFrame, model_name: str | None = None, model=None):
        """Load the cached chunk embeddings and the model used to embed questions.

        `model` can be an already loaded copy (the router shares it: one copy in memory).
        """
        from regqa import embed

        model_name = model_name or embed.model_name_from_env()
        vectors = embed.load_embeddings(model_name)
        model = model if model is not None else embed.load_model(model_name)

        def encode_query(query: str) -> np.ndarray:
            return embed.encode(model, [embed.query_text(query, model_name)])[0]

        return cls(chunks, vectors, encode_query, model_name)


def ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """Rank of each chunk (1 = best score), ties broken by chunk order like top_k."""
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


class HybridRetriever:
    """Combine keyword and semantic search with Reciprocal Rank Fusion (RRF).

    Each retriever ranks all chunks; a chunk's fused score is the sum over retrievers of
    1 / (rrf_k + rank). RRF uses only ranks, so we never have to put BM25 scores (0 to ~30)
    and cosine similarities (0 to 1) on the same scale. rrf_k = 60 is the value from the
    original paper (Cormack et al., 2009): it keeps a single rank-1 result from dominating.
    """

    def __init__(self, retrievers: list, rrf_k: int = 60):
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.chunks = retrievers[0].chunks

    @property
    def name(self) -> str:
        parts = " + ".join(r.name for r in self.retrievers)
        return f"hybrid_rrf(k={self.rrf_k}: {parts})"

    def scores(self, query: str) -> np.ndarray:
        fused = np.zeros(len(self.chunks))
        for retriever in self.retrievers:
            fused += 1.0 / (self.rrf_k + ranks_from_scores(retriever.scores(query)))
        return fused

    def search(self, query: str, k: int = 5) -> pd.DataFrame:
        return top_k(self.chunks, self.scores(query), k)


def build_retrievers(names: list[str], chunks: pd.DataFrame) -> dict:
    """Build the requested retrievers by name, loading the embedding model at most once."""
    unknown = set(names) - set(RETRIEVERS)
    if unknown:
        raise ValueError(f"Unknown retriever(s): {sorted(unknown)}")
    built: dict = {}
    if {"bm25", "hybrid"} & set(names):
        built["bm25"] = BM25Retriever(chunks)
    if {"embeddings", "hybrid"} & set(names):
        built["embeddings"] = EmbeddingRetriever.from_cache(chunks)
    if "hybrid" in names:
        built["hybrid"] = HybridRetriever([built["bm25"], built["embeddings"]])
    return {name: built[name] for name in names}


def build_retriever(name: str = DEFAULT_RETRIEVER, chunks: pd.DataFrame | None = None):
    """One retriever, the default (hybrid) unless another is named."""
    chunks = load_chunks() if chunks is None else chunks
    return build_retrievers([name], chunks)[name]
