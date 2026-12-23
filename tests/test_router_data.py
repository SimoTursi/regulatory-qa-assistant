"""Tests for the router question set (step 5a). No API calls: a fake backend stands in."""

import pandas as pd
import pytest

from regqa import generate, router_data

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
        pair = router_data.QuestionPair(
            questions=[router_data.GeneratedQuestion(text=f" q{i} ") for i in range(self.n)]
        )
        return generate.LLMResult(pair, "end_turn", "fake-model", "fake", 700, 300, "req_1")


# --- Sampling -----------------------------------------------------------------------------------
def test_sampling_skips_short_chunks_cover_pages_and_tables_of_contents():
    picked = router_data.sample_chunks(toy_chunks(), per_topic=100)
    assert not picked["chunk_id"].str.endswith(("::short", "::toc", "::0000")).any()


def test_sampling_balances_topics_and_spreads_over_documents():
    picked = router_data.sample_chunks(toy_chunks(), per_topic=8)
    assert picked["topic"].value_counts().to_dict() == {"gcp": 8, "csv_di": 8}
    assert picked.groupby("doc_id").size().to_dict() == {
        "g1": 4, "g2": 4, "c1": 2, "c2": 2, "c3": 2, "c4": 2,
    }  # fmt: skip


def test_sampling_is_reproducible():
    a = router_data.sample_chunks(toy_chunks(), per_topic=6)
    b = router_data.sample_chunks(toy_chunks(), per_topic=6)
    assert a["chunk_id"].tolist() == b["chunk_id"].tolist()


# --- Generation -----------------------------------------------------------------------------------
def test_prompt_shows_only_the_passage_text():
    chunk = next(toy_chunks().assign(title="EU GMP Annex 11", section="4.1").itertuples())
    prompt = router_data.build_qgen_prompt(chunk)
    assert chunk.text in prompt and "Annex 11" not in prompt and "4.1" not in prompt


def test_one_call_gives_two_labelled_questions():
    chunk = next(toy_chunks().itertuples())
    backend = FakeBackend()
    rows = router_data.questions_from_chunk(chunk, backend)
    assert backend.calls[0][2] is router_data.QuestionPair
    assert [r["style"] for r in rows] == ["short", "situation"]
    assert all(r["label"] == "gcp" and r["doc_id"] == "g1" and r["error"] == "" for r in rows)
    assert rows[0]["question"] == "q0" and rows[0]["request_id"] == "req_1"


def test_failed_or_short_calls_are_recorded_not_hidden():
    chunk = next(toy_chunks().itertuples())
    failed = router_data.questions_from_chunk(chunk, FakeBackend(fail=True))
    assert len(failed) == 1 and "slow network" in failed[0]["error"]
    short = router_data.questions_from_chunk(chunk, FakeBackend(n_questions=1))
    assert short[-1]["error"] == "fewer than 2" and short[-1]["question"] == ""
    extra = router_data.questions_from_chunk(chunk, FakeBackend(n_questions=3))
    assert len(extra) == 2


def test_generate_questions_numbers_rows():
    sample = router_data.sample_chunks(toy_chunks(), per_topic=2)
    out = router_data.generate_questions(sample, FakeBackend(), workers=2)
    assert len(out) == 8 and out["qid"].iloc[0] == "hq-0001" and out["qid"].is_unique


# --- Quality checks ---------------------------------------------------------------------------------
def test_lexical_overlap_counts_copied_content_words():
    passage = "The sponsor should retain essential records for the required period."
    assert router_data.lexical_overlap("Sponsor retain essential records?", passage) == 1.0
    assert router_data.lexical_overlap("How long do we keep trial files?", passage) == 0.0


def test_near_duplicates_and_closeness_to_evaluation_questions():
    texts = [
        "How long must audit trails be kept?",
        "How long must audit trails be kept ?",
        "Who signs the batch record?",
    ]
    pairs = router_data.near_duplicate_pairs(texts)
    assert [(a, b) for a, b, _ in pairs] == [(0, 1)]
    close = router_data.closest_to(texts, ["Who signs the batch record?"])
    assert close[2] == pytest.approx(1.0) and close[0] < 0.5


def test_load_dataset_drops_failed_rows(tmp_path):
    gen = tmp_path / "g.csv"
    pd.DataFrame(
        [
            {
                "qid": "hq-1",
                "question": "ok?",
                "label": "pv",
                "doc_id": "d",
                "source": "haiku",
                "error": "",
            },
            {
                "qid": "hq-2",
                "question": "",
                "label": "pv",
                "doc_id": "d",
                "source": "haiku",
                "error": "timeout",
            },
        ]  # fmt: skip
    ).to_csv(gen, index=False)
    data = router_data.load_dataset(gen, router_data.OUT_OF_SCOPE)
    assert "hq-2" not in set(data["qid"]) and "hq-1" in set(data["qid"])
    assert (data["label"] == "out_of_scope").sum() == 60


# --- The handwritten out-of-scope file ---------------------------------------------------------------
def test_out_of_scope_file_is_valid():
    oos = pd.read_csv(router_data.OUT_OF_SCOPE)
    assert len(oos) == 60 and oos["qid"].is_unique and oos["question"].is_unique
    assert set(oos["label"]) == {"out_of_scope"}
    # Groups for the split: 10 categories of 6, so a category is never in train and test at once.
    assert oos.groupby("doc_id").size().eq(6).all() and oos["doc_id"].nunique() == 10


def test_out_of_scope_questions_do_not_copy_evaluation_questions():
    oos = pd.read_csv(router_data.OUT_OF_SCOPE)["question"].tolist()
    close = router_data.closest_to(oos, router_data.eval_questions())
    assert max(close) < router_data.TOO_CLOSE_TO_EVAL


def test_smoke_listing_is_grouped_and_wrapped():
    chunks = toy_chunks()
    out = router_data.generate_questions(
        router_data.sample_chunks(chunks, per_topic=1), FakeBackend()
    )
    out.loc[0, "question"] = "word " * 40
    text = router_data.smoke_listing(out, chunks, width=60)
    assert text.count("[gcp]") == 1 and "short" in text and "overlap" in text
    assert max(len(line) for line in text.splitlines()) <= 60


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
    assert router_data.guideline_code(text) != ""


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
    assert router_data.guideline_code(text) == ""


def test_load_dataset_drops_questions_with_document_codes(tmp_path):
    gen = tmp_path / "g.csv"
    pd.DataFrame(
        [
            {
                "qid": "hq-1",
                "question": "Is Q10 mandatory?",
                "label": "gmp",
                "doc_id": "d",
                "source": "haiku",
                "error": "",
            },
            {
                "qid": "hq-2",
                "question": "Is the quality system model mandatory?",
                "label": "gmp",
                "doc_id": "d",
                "source": "haiku",
                "error": "",
            },
        ]  # fmt: skip
    ).to_csv(gen, index=False)
    qids = set(router_data.load_dataset(gen, tmp_path / "none.csv")["qid"])
    assert qids == {"hq-2"}


def test_load_dataset_excludes_copies_of_evaluation_questions(tmp_path):
    gen = tmp_path / "g.csv"
    pd.DataFrame(
        [
            {
                "qid": "hq-1",
                "question": "What exactly is an estimand in a clinical trial?",
                "label": "gcp",
                "doc_id": "d",
                "source": "haiku",
                "error": "",
            },
            {
                "qid": "hq-2",
                "question": "How often should monitors visit trial sites?",
                "label": "gcp",
                "doc_id": "d",
                "source": "haiku",
                "error": "",
            },
        ]  # fmt: skip
    ).to_csv(gen, index=False)  # gold_dev has "What is an estimand in a clinical trial?"
    none = tmp_path / "none.csv"
    assert set(router_data.load_dataset(gen, none)["qid"]) == {"hq-2"}
    assert len(router_data.load_dataset(gen, none, exclude_close_to_eval=False)) == 2


def test_dataset_figures_are_drawn(tmp_path):
    from regqa import router_plots

    r = {
        "by_label": {"gcp": 99, "pv": 100, "out_of_scope": 60},
        "docs_by_label": {"gcp": 4, "pv": 4, "out_of_scope": 10},
        "overlap_by_question": {f"hq-{i}": i / 50 for i in range(50)},
        "overlap_gold_dev_reference": 0.667,
    }
    paths = router_plots.make_dataset_figures(r, tmp_path)
    assert [p.name for p in paths] == ["dataset_questions_per_label.png", "dataset_overlap.png"]
    assert all(p.stat().st_size > 10_000 for p in paths)
    md = router_data.report_markdown(
        {**r, "n_questions": 259, "n_calls_failed": 0, "words_median": 17, "overlap_median": 0.45,
         "share_overlap_over_0_8": 0.07, "near_duplicates": [], "too_close_to_eval": [],
         "dropped_guideline_code": [], "overlap_by_style": {}},
        {"generated": "g", "out_of_scope": "o", "git_commit": "abc"},
        ["![Questions per label](figures/dataset_questions_per_label.png)"],
    )  # fmt: skip
    assert "](figures/dataset_questions_per_label.png)" in md
