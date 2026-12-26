"""Tests for the generated questions. No API calls: a fake backend stands in."""

import pandas as pd
import pytest

from regqa.answer import generate
from regqa.measure import eval_questions, question_generator

LONG = " ".join(f"word{i}" for i in range(150))


def toy_chunks() -> pd.DataFrame:
    rows = []
    # gcp: 2 docs, csv_di: 4 docs, plus one short chunk and one table of contents per doc.
    for topic, docs in (("gcp", ["g1", "g2"]), ("csv_di", ["c1", "c2", "c3", "c4"])):
        for doc in docs:
            for n in range(10):
                rows.append((f"{doc}::{n:04d}", doc, topic, 150, f"{doc} text {n} {LONG}"))
            rows.append((f"{doc}::short", doc, topic, 20, "Title page"))
            toc = "1. Scope .......... 3\n2. Terms .......... 4\n3. Rules .......... 5\n" + LONG
            rows.append((f"{doc}::toc", doc, topic, 150, toc))
    return pd.DataFrame(rows, columns=["chunk_id", "doc_id", "topic", "n_words", "text"])


class FakeBackend:
    name, model, settings = "fake", "fake-model", {}

    def __init__(self, n_questions=2, fail=False):
        self.n, self.fail, self.calls = n_questions, fail, []

    def generate(self, system, user, output_format=None):
        self.calls.append((system, user, output_format))
        if self.fail:
            raise TimeoutError("slow network")
        pair = question_generator.QuestionPair(
            questions=[question_generator.GeneratedQuestion(text=f" q{i} ") for i in range(self.n)]
        )
        return generate.LLMResult(pair, "end_turn", "fake-model", "fake", 700, 300, "req_1")


# --- Sampling -----------------------------------------------------------------------------------
def test_sampling_skips_short_chunks_cover_pages_and_tables_of_contents():
    picked = question_generator.sample_chunks(toy_chunks(), per_topic=100)
    assert not picked["chunk_id"].str.endswith(("::short", "::toc", "::0000")).any()


def test_sampling_balances_topics_and_spreads_over_documents():
    picked = question_generator.sample_chunks(toy_chunks(), per_topic=8)
    assert picked["topic"].value_counts().to_dict() == {"gcp": 8, "csv_di": 8}
    assert picked.groupby("doc_id").size().to_dict() == {
        "g1": 4, "g2": 4, "c1": 2, "c2": 2, "c3": 2, "c4": 2,
    }  # fmt: skip


def test_sampling_is_reproducible():
    a = question_generator.sample_chunks(toy_chunks(), per_topic=6)
    b = question_generator.sample_chunks(toy_chunks(), per_topic=6)
    assert a["chunk_id"].tolist() == b["chunk_id"].tolist()


# --- Generation -----------------------------------------------------------------------------------
def test_prompt_shows_only_the_passage_text():
    chunk = next(toy_chunks().assign(title="EU GMP Annex 11", section="4.1").itertuples())
    prompt = question_generator.build_qgen_prompt(chunk)
    assert chunk.text in prompt and "Annex 11" not in prompt and "4.1" not in prompt


def test_one_call_gives_two_labelled_questions():
    chunk = next(toy_chunks().itertuples())
    backend = FakeBackend()
    rows = question_generator.questions_from_chunk(chunk, backend)
    assert backend.calls[0][2] is question_generator.QuestionPair
    assert [r["style"] for r in rows] == ["short", "situation"]
    assert all(r["label"] == "gcp" and r["doc_id"] == "g1" and r["error"] == "" for r in rows)
    assert rows[0]["question"] == "q0" and rows[0]["request_id"] == "req_1"


def test_failed_or_short_calls_are_recorded_not_hidden():
    chunk = next(toy_chunks().itertuples())
    failed = question_generator.questions_from_chunk(chunk, FakeBackend(fail=True))
    assert len(failed) == 1 and "slow network" in failed[0]["error"]
    short = question_generator.questions_from_chunk(chunk, FakeBackend(n_questions=1))
    assert short[-1]["error"] == "fewer than 2" and short[-1]["question"] == ""
    extra = question_generator.questions_from_chunk(chunk, FakeBackend(n_questions=3))
    assert len(extra) == 2


def test_generate_questions_numbers_rows():
    sample = question_generator.sample_chunks(toy_chunks(), per_topic=2)
    out = question_generator.generate_questions(sample, FakeBackend(), workers=2)
    assert len(out) == 8 and out["qid"].iloc[0] == "hq-0001" and out["qid"].is_unique


# --- Quality checks ---------------------------------------------------------------------------------
def test_closeness_to_evaluation_questions():
    texts = [
        "How long must audit trails be kept?",
        "How long must audit trails be kept ?",
        "Who signs the batch record?",
    ]
    close = question_generator.closest_to(texts, ["Who signs the batch record?"])
    assert close[2] == pytest.approx(1.0) and close[0] < 0.5


# --- Document-code filter -------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "Is the ICH Q10 quality system model mandatory?",
        "What extra elements in Q10 are required?",
        "What does E6(R3) say about service providers?",
        "Is our LIMS covered by Annex 11?",
        "Do we need audit trails under 21 CFR Part 11?",
        "Which GVP module covers signal management?",
        "How is the CTD organised in M4E(R2)?",
    ],
)
def test_questions_naming_a_corpus_document_are_caught(text):
    assert question_generator.guideline_code(text) != ""


@pytest.mark.parametrize(
    "text",
    [
        "How do we code this AE in the E2B submission?",  # data standard, not a corpus document
        "Can we group liver reactions under one SOC in the SmPC?",
        "What goes in the animal section of an IND dossier?",
        "Should we report this in Q1 or wait for the annual review?",
        "Which part of the process needs 11 checks?",
    ],
)
def test_ordinary_regulatory_terms_are_kept(text):
    assert question_generator.guideline_code(text) == ""


def test_only_usable_questions_are_kept(tmp_path):
    rows = {
        "hq-1": ("How often should monitors visit trial sites?", ""),
        "hq-2": ("", "timeout"),  # failed call
        "hq-3": ("Is Q10 mandatory?", ""),  # names a document
        "hq-4": ("What exactly is an estimand in a clinical trial?", ""),  # copy of a curated one
    }
    path = tmp_path / "g.csv"
    pd.DataFrame([{"qid": qid, "question": q, "error": e} for qid, (q, e) in rows.items()]).to_csv(
        path, index=False
    )
    assert question_generator.usable_questions(path)["qid"].tolist() == ["hq-1"]


def test_the_saved_split_matches_the_usable_questions():
    split = pd.read_csv(eval_questions.SPLIT_PATH)
    assert len(split) == 487 and set(split["qid"]) == set(
        question_generator.usable_questions()["qid"]
    )
