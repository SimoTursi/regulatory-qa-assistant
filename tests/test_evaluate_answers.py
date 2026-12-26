"""Tests for the answer evaluation, with a fake model: no API calls."""

import json

import pandas as pd
import pytest

from regqa.answer import audit, generate
from regqa.answer.generate import LLMResult, ModelAnswer, Statement
from regqa.measure import evaluate_answers as ea


def passages() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "chunk_id": ["a11::0", "p11::0"],
            "doc_id": ["ec_gmp_annex11", "fda_part11"],
            "doc_sha256": ["x", "y"],
            "title": ["EU GMP Annex 11", "FDA Part 11"],
            "issuer": ["EC", "FDA"],
            "version": ["2011", "2003"],
            "status": ["final", "final"],
            "section": ["14", "II"],
            "page_start": [4, 6],
            "page_end": [4, 6],
            "text": [
                "Electronic records may be signed electronically.",
                "Part 11 applies to electronic records.",
            ],
            "source_url": ["u1", "u2"],
            "score": [0.03, 0.02],
            "rank": [1, 2],
        }
    )


class FakeRetriever:
    name = "fake"

    def search(self, query, k=5):
        return passages().head(k)


class FakeBackend:
    """Answers 'sign' questions citing P1 (the gold passage), declines everything else."""

    name, model, settings = "fake", "claude-haiku-5-5", {}

    def generate(self, system, user):
        if "No documents are provided" in system:  # baseline: answers everything
            ans = ModelAnswer(
                gaps=[],
                status="answered",
                statements=[Statement(text="From memory.", citations=[])],
            )
        elif "sign" in user.split("<question>")[-1]:
            ans = ModelAnswer(
                gaps=[], status="answered", statements=[Statement(text="Yes.", citations=["P1"])]
            )
        else:
            ans = ModelAnswer(gaps=[], status="not_covered", statements=[])
        return LLMResult(ans, "end_turn", self.model, self.name, 1000, 100)


def questions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("spec-01", "answerable", "answerable", "Can we sign records electronically?",
             "ec_gmp_annex11", "may be signed electronically"),
            ("gcp-99", "answerable", "answerable", "Who keeps the trial master file?",
             "ich_e6r3", "essential records"),
            ("oos-01", "unanswerable", "out_of_scope", "Paracetamol dose?", "", ""),
        ],
        columns=["qid", "kind", "category", "question", "doc_id", "evidence"],
    )  # fmt: skip


def record_for(question, answer):
    rec = generate.AnswerRecord(question, answer.status, answer.statements, passages(),
                                generate.passage_ids(passages()), None, None, 0.1)  # fmt: skip
    return rec


# --- Scoring --------------------------------------------------------------------------------------
def test_gold_rank_finds_the_evidence_passage():
    assert ea.gold_rank(passages(), "ec_gmp_annex11", "may be signed electronically") == 1
    assert ea.gold_rank(passages(), "ich_e6r3", "essential records") is None


def test_cited_gold_checks_the_cited_passage_not_just_any():
    good = ModelAnswer(
        gaps=[], status="answered", statements=[Statement(text="x", citations=["P1"])]
    )
    other = ModelAnswer(
        gaps=[], status="answered", statements=[Statement(text="x", citations=["P2"])]
    )
    ev = ("ec_gmp_annex11", "may be signed electronically")
    assert ea.cited_gold(record_for("q", good), *ev)
    assert not ea.cited_gold(record_for("q", other), *ev)


@pytest.mark.parametrize(
    "kind,status,rank,cites,expected",
    [
        ("answerable", "answered", 1, True, "answered_cites_gold"),
        ("answerable", "answered", 1, False, "answered_other_passages"),
        ("answerable", "not_covered", 2, False, "refused_gold_retrieved"),
        ("answerable", "not_covered", None, False, "refused_gold_not_retrieved"),
        ("unanswerable", "not_covered", None, False, "correct_refusal"),
        ("unanswerable", "answered", None, False, "answered_unanswerable"),
        ("answerable", "invalid", 1, False, "invalid"),
    ],
)
def test_outcome_classes(kind, status, rank, cites, expected):
    assert ea.outcome(kind, status, rank, cites) == expected


def test_cost_uses_the_assumed_prices():
    assert ea.cost_usd("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert ea.cost_usd("unknown-model", 10, 10) is None


# --- End to end with fakes --------------------------------------------------------------------------
def test_run_evaluation_end_to_end(tmp_path):
    log = tmp_path / "audit.jsonl"
    runs, base = ea.run_evaluation(
        questions(), FakeRetriever(), FakeBackend(), repeats=2, k=2, run_id="t1", log_path=log
    )
    assert len(runs) == 6 and len(base) == 3
    by_q = runs.groupby("qid")["outcome"].first().to_dict()
    assert by_q == {
        "spec-01": "answered_cites_gold",
        "gcp-99": "refused_gold_not_retrieved",
        "oos-01": "correct_refusal",
    }
    entries = audit.read_entries(log)
    assert len(entries) == 6
    assert {e["context"]["run_id"] for e in entries} == {"t1"}
    assert {e["context"]["source"] for e in entries} == {"evaluation"}

    s = ea.summarise(runs, base, "claude-haiku-5-5")
    assert s["answerable"]["answered_cites_gold"] == 0.5
    assert s["answerable"]["cites_gold_when_retrieved"] == 1.0
    assert s["unanswerable"]["correct_refusal"] == 1.0
    assert s["consistency"]["same_status_all_repeats"] == 1.0
    assert s["baseline_no_retrieval"]["unanswerable_correct_refusal"] == 0.0
    assert s["baseline_no_retrieval"]["unanswerable_answered_qids"] == ["oos-01"]
    assert s["estimated_cost_usd"] > 0
    md = ea.summary_markdown(s, {"model": "m", "prompt_version": "1.0", "retriever": "r",
                                 "k": 2, "run_id": "t1", "git_commit": "abc"})  # fmt: skip
    assert "Unanswerable: correctly declined | 100%" in md
    assert "Answered anyway: oos-01" in md
    assert ea.plot_outcomes(s, tmp_path / "o.png").exists()
    assert ea.plot_refusals(s, tmp_path / "r.png").exists()
    json.dumps(s, default=str)  # the summary must be serialisable


def test_inconsistent_statuses_are_reported():
    runs = pd.DataFrame(
        {"qid": ["q1", "q1", "q2", "q2"], "kind": ["answerable"] * 4, "category": ["a"] * 4,
         "repeat": [1, 2, 1, 2], "status": ["answered", "not_covered", "answered", "answered"],
         "outcome": ["answered_cites_gold", "refused_gold_retrieved"] + ["answered_cites_gold"] * 2,
         "gold_rank_in_top_k": [1, 1, 1, 1], "cites_gold": [True, False, True, True],
         "invented_citations": [0] * 4, "uncited_statements": [0] * 4,
         "input_tokens": [1] * 4, "output_tokens": [1] * 4, "latency_s": [1.0, 2.0, 3.0, 4.0]}
    )  # fmt: skip
    s = ea.summarise(runs, None, "claude-haiku-5-5")
    assert s["consistency"]["same_status_all_repeats"] == 0.5
    assert s["consistency"]["inconsistent_qids"] == ["q1"]


# --- The real question files --------------------------------------------------------------------------
def test_question_files_load_without_overlap():
    q = ea.load_questions()
    assert set(q["kind"]) == {"answerable", "unanswerable"}
    assert q["qid"].is_unique


def test_unanswerable_file_is_well_formed():
    u = pd.read_csv(ea.UNANSWERABLE_DEV, dtype=str).fillna("")
    assert len(u) >= 10
    assert set(u["category"]) == {"out_of_scope", "not_in_corpus", "decision"}
    assert set(u["expected"]) == {"not_covered"} and set(u["split"]) == {"dev"}


def test_estimate_counts_repeats_and_baseline():
    with_base = ea.estimate_cost(10, 3, True, "claude-haiku-5-5")
    without = ea.estimate_cost(10, 3, False, "claude-haiku-5-5")
    assert with_base > without > 0
