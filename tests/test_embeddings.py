"""Tests for embedding search, hybrid fusion and the embedding cache.

No real model is loaded: a fake encoder maps texts to hand-made vectors, so the tests are
fast, offline and check our logic (ranking, fusion, cache safety), not the model's quality.
"""

import json

import numpy as np
import pandas as pd
import pytest

from regqa import embed, evaluate, retrieve


def toy_chunks() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "chunk_id": ["q7::0", "e6::0", "gvp::0", "annex11::0"],
            "doc_id": ["q7", "e6", "gvp", "annex11"],
            "heading": ["6.13", "2.1 Consent", "VI.C.3", "9. Audit Trails"],
            "text": [
                "Records should be retained for at least 1 year after the expiry date.",
                "Freely given informed consent should be obtained from every participant.",
                "Serious ICSRs within 15 days.",
                "A record of all GMP-relevant changes and deletions.",
            ],
        }
    )


# Fake "meaning" axes: retention, consent, safety reporting, audit trail.
CHUNK_VECTORS = np.eye(4, dtype=np.float32)


def fake_encode(query: str) -> np.ndarray:
    """Pretend the model understands synonyms: 'keep' means retention, no shared words needed."""
    q = query.lower()
    vec = np.array(
        [
            "keep" in q or "how long" in q,
            "permission" in q or "agree" in q,
            "side effect" in q or "adverse" in q,
            "who changed" in q,
        ],
        dtype=np.float32,
    )
    return vec / (np.linalg.norm(vec) or 1.0)


def embedding_retriever() -> retrieve.EmbeddingRetriever:
    return retrieve.EmbeddingRetriever(toy_chunks(), CHUNK_VECTORS, fake_encode, "fake")


# --- Embedding retriever -----------------------------------------------------------------
def test_embedding_search_matches_meaning_without_shared_words():
    # "keep" never appears in the chunk text: BM25 would score it 0, embeddings find it.
    result = embedding_retriever().search("How long must we keep batch documentation?", k=2)
    assert result.iloc[0]["chunk_id"] == "q7::0"
    assert list(result["rank"]) == [1, 2]
    assert result["score"].is_monotonic_decreasing


def test_bm25_misses_the_synonym_that_embeddings_catch():
    bm25_scores = retrieve.BM25Retriever(toy_chunks()).scores("keep paperwork")
    assert bm25_scores.max() == 0  # no word in common with any chunk


def test_embedding_retriever_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="4 chunks but 3 embeddings"):
        retrieve.EmbeddingRetriever(toy_chunks(), CHUNK_VECTORS[:3], fake_encode)


def test_embedding_retriever_name_includes_the_model():
    assert embedding_retriever().name == "embeddings(fake)"


# --- Ranks and Reciprocal Rank Fusion -----------------------------------------------------
def test_ranks_from_scores_breaks_ties_by_chunk_order():
    ranks = retrieve.ranks_from_scores(np.array([0.5, 0.9, 0.5, 0.1]))
    assert list(ranks) == [2, 1, 3, 4]


class FixedRetriever:
    """A retriever that always returns the same scores (to test fusion in isolation)."""

    def __init__(self, scores, name):
        self.chunks = toy_chunks()
        self._scores = np.array(scores, dtype=float)
        self.name = name

    def scores(self, query):
        return self._scores


def test_rrf_prefers_a_chunk_both_retrievers_like():
    # Chunk 0: rank 1 for A, rank 4 for B. Chunk 1: rank 2 for both.
    a = FixedRetriever([0.9, 0.8, 0.2, 0.1], "A")
    b = FixedRetriever([0.0, 0.8, 0.5, 0.9], "B")
    hybrid = retrieve.HybridRetriever([a, b], rrf_k=60)
    fused = hybrid.scores("anything")
    assert fused[0] == pytest.approx(1 / 61 + 1 / 64)
    assert fused[1] == pytest.approx(1 / 62 + 1 / 62)
    assert hybrid.search("anything", k=1).iloc[0]["chunk_id"] == "e6::0"  # chunk 1


def test_rrf_ignores_score_scale():
    # Multiplying one retriever's scores by 1000 must not change the fused ranking.
    a = FixedRetriever([3.0, 1.0, 2.0, 0.0], "A")
    b = FixedRetriever([0.1, 0.4, 0.2, 0.3], "B")
    b_big = FixedRetriever([100.0, 400.0, 200.0, 300.0], "B")
    small = retrieve.HybridRetriever([a, b]).search("q", k=4)["chunk_id"].tolist()
    big = retrieve.HybridRetriever([a, b_big]).search("q", k=4)["chunk_id"].tolist()
    assert small == big


def test_hybrid_name_lists_its_parts():
    hybrid = retrieve.HybridRetriever([FixedRetriever([0] * 4, "A"), FixedRetriever([0] * 4, "B")])
    assert hybrid.name == "hybrid_rrf(k=60: A + B)"


# --- Embedding cache -------------------------------------------------------------------------
def write_cache(tmp_path, chunks_path, vectors, model="org/my-model"):
    npy, meta = embed.cache_paths(model, tmp_path)
    np.save(npy, vectors)
    meta.write_text(
        json.dumps({"n_chunks": len(vectors), "chunks_sha256": embed.sha256_file(chunks_path)}),
        encoding="utf-8",
    )


def test_cache_round_trip(tmp_path):
    chunks_path = tmp_path / "chunks.parquet"
    toy_chunks().to_parquet(chunks_path)
    write_cache(tmp_path, chunks_path, CHUNK_VECTORS)
    loaded = embed.load_embeddings("org/my-model", chunks_path, tmp_path)
    assert np.array_equal(loaded, CHUNK_VECTORS)


def test_cache_is_refused_when_chunks_change(tmp_path):
    chunks_path = tmp_path / "chunks.parquet"
    toy_chunks().to_parquet(chunks_path)
    write_cache(tmp_path, chunks_path, CHUNK_VECTORS)
    toy_chunks().head(3).to_parquet(chunks_path)  # re-chunking produced a different file
    with pytest.raises(ValueError, match="different chunks.parquet"):
        embed.load_embeddings("org/my-model", chunks_path, tmp_path)


def test_missing_cache_tells_how_to_build_it(tmp_path):
    chunks_path = tmp_path / "chunks.parquet"
    toy_chunks().to_parquet(chunks_path)
    with pytest.raises(FileNotFoundError, match="make embed"):
        embed.load_embeddings("org/my-model", chunks_path, tmp_path)


def test_cache_file_names_are_safe():
    npy, meta = embed.cache_paths("BAAI/bge-small-en-v1.5", embed.PROCESSED)
    assert npy.name == "embeddings_bge-small-en-v1.5.npy"
    assert meta.name == "embeddings_bge-small-en-v1.5.json"


def test_query_instruction_only_for_queries_of_known_models():
    assert embed.query_text("audit trail?", "BAAI/bge-small-en-v1.5").startswith("Represent")
    assert embed.query_text("audit trail?", "other/model") == "audit trail?"


def test_passage_text_includes_the_heading():
    assert embed.passage_texts(toy_chunks())[3].startswith("9. Audit Trails\n")


# --- Comparison report -------------------------------------------------------------------------
def test_comparison_table_lines_up_ranks_per_question():
    base = pd.DataFrame({"qid": ["q1", "q2"], "topic": ["gmp"] * 2, "question": ["a", "b"]})
    per_q = {
        "bm25": base.assign(first_relevant_rank=[1, None], first_doc_rank=[1, 3]),
        "embeddings": base.assign(first_relevant_rank=[2, 4], first_doc_rank=[1, 1]),
    }
    ranks = evaluate.compare_ranks(per_q)
    assert ranks["bm25"].tolist()[0] == 1 and pd.isna(ranks["bm25"].tolist()[1])
    assert ranks["embeddings"].tolist() == [2, 4]
    summaries = {k: evaluate.summarise(v) for k, v in per_q.items()}
    md = evaluate.comparison_markdown(summaries, ranks, {"bm25": "B", "embeddings": "E"}, "g.csv")
    assert "| B | 0.500 |" in md
    assert "| q2 |  | 4 | b |" in md
    assert "1 of 2" in md and "2 of 2" in md


def test_default_retriever_is_hybrid():
    assert retrieve.DEFAULT_RETRIEVER == "hybrid"


def test_unknown_retriever_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        retrieve.build_retrievers(["bm25", "magic"], toy_chunks())
