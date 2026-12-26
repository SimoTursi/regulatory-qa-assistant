"""Tests for BM25 retrieval, relevance matching, metrics and the gold set."""

import pandas as pd
import pytest

from regqa.answer import retrieve
from regqa.measure import eval_questions, evaluate, question_generator


def toy_chunks() -> pd.DataFrame:
    rows = [
        (
            "annex11::0",
            "annex11",
            "9. Audit Trails",
            "A record of all GMP-relevant changes and deletions.",
        ),
        (
            "e6::0",
            "e6",
            "2.1 Consent",
            "Freely given informed consent should be obtained from every participant.",
        ),
        (
            "gvp::0",
            "gvp",
            "VI.C.3",
            "Serious ICSRs within 15 days, non-serious ICSRs within 90 days.",
        ),
        (
            "q7::0",
            "q7",
            "6.13",
            "Records should be retained for at least 1 year after the expiry date.",
        ),
    ]
    return pd.DataFrame(rows, columns=["chunk_id", "doc_id", "heading", "text"])


# --- Tokenizer and BM25 ------------------------------------------------------------------
def test_tokenize_keeps_regulatory_identifiers():
    assert retrieve.tokenize("ICH E6(R3) and 21 CFR Part 11") == [
        "ich",
        "e6",
        "r3",
        "21",
        "cfr",
        "part",
        "11",
    ]


def test_bm25_ranks_the_matching_chunk_first():
    retriever = retrieve.BM25Retriever(toy_chunks())
    assert retriever.search("audit trail deletions", k=2).iloc[0]["chunk_id"] == "annex11::0"
    assert retriever.search("how many days for serious ICSRs", k=2).iloc[0]["chunk_id"] == "gvp::0"


def test_bm25_returns_ranks_and_k_results():
    result = retrieve.BM25Retriever(toy_chunks()).search("informed consent", k=3)
    assert list(result["rank"]) == [1, 2, 3]
    assert result["score"].is_monotonic_decreasing


# --- Relevance -----------------------------------------------------------------------------
def test_relevance_ignores_typographic_differences():
    text = "A sponsor may transfer the sponsor’s trial–related   activities"
    assert evaluate.is_relevant("e6", text, "e6", "sponsor's trial-related activities")


def test_relevance_requires_the_right_document():
    assert not evaluate.is_relevant("e8", "the same words", "e6", "the same words")


# --- Metrics -------------------------------------------------------------------------------
def test_metrics_on_known_ranks():
    s = evaluate.summarise(pd.DataFrame({"rank": [1, 3, None, 6]}))
    assert s["hit@1"] == 0.25
    assert s["hit@5"] == 0.5
    assert s["hit@10"] == 0.75
    assert s["mrr@10"] == pytest.approx((1 + 1 / 3 + 0 + 1 / 6) / 4)


def test_evaluate_retriever_end_to_end_on_toy_data():
    gold = pd.DataFrame(
        [
            (
                "q1",
                "csv_di",
                "annex11",
                "Is an audit trail of GMP changes needed?",
                "GMP-relevant changes and deletions",
            ),
            (
                "q2",
                "gmp",
                "q7",
                "How long to keep batch records?",
                "at least 1 year after the expiry date",
            ),
        ],
        columns=["qid", "topic", "doc_id", "question", "evidence"],
    )
    per_q = evaluate.evaluate_retriever(retrieve.BM25Retriever(toy_chunks()), gold, k=4)
    assert list(per_q["rank"]) == [1, 1]


def test_validate_gold_flags_missing_evidence():
    gold = pd.DataFrame(
        [("q1", "annex11", "invented sentence that is not in the text"), ("q2", "nope", "x")],
        columns=["qid", "doc_id", "evidence"],
    )
    problems = evaluate.validate_gold(gold, toy_chunks())
    assert "q1: evidence not found in annex11" in problems
    assert "q2: unknown doc_id 'nope'" in problems


# --- The real gold set ------------------------------------------------------------------------
def test_gold_dev_file_is_well_formed():
    gold = evaluate.load_gold()
    assert len(gold) >= 30
    assert set(gold["split"]) == {"dev"}
    assert gold["evidence"].str.split().str.len().min() >= 5  # quotes long enough to be specific
    assert set(gold["topic"]) == {"gcp", "csv_di", "pv", "gmp", "submissions"}


@pytest.mark.skipif(not retrieve.CHUNKS_PATH.exists(), reason="run `make chunk` first")
def test_every_gold_evidence_is_in_the_chunks():
    problems = evaluate.validate_gold(evaluate.load_gold(), retrieve.load_chunks())
    assert problems == []


# --- Generated questions and the final test ------------------------------------------------------
def test_split_keeps_the_questions_of_a_passage_together():
    split = eval_questions.make_split(question_generator.usable_questions())
    assert (split.groupby("chunk_id")["split"].nunique() == 1).all()
    assert set(split["split"]) == {"dev", "test"} and split["qid"].is_unique


def test_split_is_never_redrawn(tmp_path):
    path = tmp_path / "split.csv"
    path.write_text("frozen")
    assert eval_questions.main(path) == 0 and path.read_text() == "frozen"


def test_final_test_uses_the_test_questions_and_runs_once(tmp_path, monkeypatch):
    asked = []
    questions = pd.DataFrame(
        {
            "qid": ["a", "b"],
            "topic": ["gmp", "gmp"],
            "doc_id": ["annex11", "q7"],
            "question": ["audit trail?", "batch records?"],
            "evidence": ["GMP-relevant changes", "at least 1 year"],
        }
    )
    monkeypatch.setattr(evaluate, "load_chunks", toy_chunks)
    monkeypatch.setattr(
        eval_questions, "load_generated", lambda split, chunks: asked.append(split) or questions
    )
    monkeypatch.setattr(
        evaluate,
        "build_retrievers",
        lambda names, chunks: {n: retrieve.BM25Retriever(chunks) for n in names},
    )
    monkeypatch.setattr(evaluate, "run_metadata", lambda *a: {})
    monkeypatch.setattr(evaluate, "REPORT_DIR", tmp_path)
    assert evaluate.main(["--questions", "test"]) == 0
    assert "**2 of 2**" in (tmp_path / "search_final_test.md").read_text()
    assert (tmp_path / "figures" / "search_final_test.png").exists()
    assert evaluate.main(["--questions", "test"]) == 0
    assert asked == ["test"]
