"""The app: logging, sources, decisions, and the real page run with fakes (no model, no API)."""

from pathlib import Path

import pandas as pd
import pytest

from regqa.answer import app_logic, audit, generate, retrieve
from regqa.answer.generate import LLMResult, ModelAnswer, Statement
from regqa.common import PROJECT_ROOT, REPORTS

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
PASSAGES = pd.DataFrame(
    {
        "chunk_id": ["annex11::0010", "part11::0003", "e6::0001"],
        "doc_id": ["ec_gmp_annex11", "part11", "ich_e6r3"],
        "doc_sha256": ["aaa", "bbb", "ccc"],
        "title": ["EU GMP Annex 11", "FDA Part 11 guidance", "ICH E6(R3)"],
        "issuer": ["EC", "FDA", "ICH"],
        "status": ["final"] * 3,
        "version": ["2011", "2003", "2025"],
        "section": ["14", "", "2.1"],
        "page_start": [4, 7, 3],
        "page_end": [4, 8, 3],
        "text": ["Records may be signed electronically.", "Part 11 scope.", "Consent first."],
        "source_url": ["https://example.org/a11.pdf", "https://www.fda.gov/media/1/download", ""],
        "score": [0.9, 0.5, 0.1],
        "rank": [1, 2, 3],
    }
)


class FakeRetriever:
    name = "fake_hybrid"

    def search(self, query, k=5):
        return PASSAGES.head(k)


class FakeBackend:
    name, model, settings = "fake", "fake-model", {}

    def generate(self, system, user):
        answer = ModelAnswer(
            status="answered",
            statements=[Statement(text="Records may be signed electronically.", citations=["P1"])],
            gaps=["Nothing about wet-ink signatures."],
        )
        return LLMResult(answer, "end_turn", self.model, self.name, 100, 20, "req_1")


def test_a_question_is_answered_and_logged(tmp_path):
    log = tmp_path / "audit.jsonl"
    record, entry = app_logic.run_question("sign?", FakeRetriever(), FakeBackend(), log_path=log)
    logged = audit.read_entries(log)
    assert record.status == "answered"
    assert len(logged) == 1 and logged[0]["entry_id"] == entry["entry_id"]
    assert logged[0]["context"] == {"source": "app"}  # nothing about the topic


def test_every_document_is_described_in_the_app_and_in_the_readme():
    groups = app_logic.documents_by_topic()
    docs = [d for group in groups.values() for d in group]
    readme = (APP.parents[1] / "README.md").read_text(encoding="utf-8")
    assert len(docs) == 24 and set(groups) == set(app_logic.TOPIC_MEANING)
    assert all(d["covers"] and d["covers"] in readme for d in docs)


def test_sources_mark_citations_and_link_to_the_page(tmp_path):
    record, _ = app_logic.run_question(
        "sign?", FakeRetriever(), FakeBackend(), log_path=tmp_path / "a.jsonl"
    )
    cards = app_logic.passage_cards(record)
    assert [c["cited"] for c in cards] == [True, False, False]
    assert cards[0]["link"].endswith("a11.pdf#page=4") and "at this page" in cards[0]["link_label"]
    assert cards[1]["link_label"] == "Download the PDF (see page 7)"
    assert cards[2]["link"] == ""  # no address: no link, never a broken one
    assert "section 14" in app_logic.statement_lines(record)[0]


def test_decisions_are_appended_and_latest_wins(tmp_path):
    path = tmp_path / "decisions.jsonl"
    assert app_logic.current_decision("e1", path) is None
    app_logic.append_decision(app_logic.decision_entry("e1", "confirmed", " ST "), path)
    app_logic.append_decision(app_logic.decision_entry("e2", "confirmed", "ST"), path)
    app_logic.append_decision(app_logic.decision_entry("e1", "rejected", "ST", "US only"), path)
    rows = audit.read_entries(path)
    assert [(r["entry_id"], r["decision"]) for r in rows] == [
        ("e1", "confirmed"), ("e2", "confirmed"), ("e1", "rejected"),
    ]  # fmt: skip
    assert rows[0]["reviewer"] == "ST" and rows[0]["timestamp_utc"].endswith("Z")
    assert app_logic.current_decision("e1", path)["decision"] == "rejected"
    assert app_logic.current_decision("e2", path)["decision"] == "confirmed"


@pytest.mark.parametrize(
    ("decision", "reviewer", "note", "message"),
    [
        (None, "ST", "", "Choose a decision"),
        ("maybe", "ST", "", "Choose a decision"),
        ("confirmed", "  ", "", "initials"),
        ("rejected", "ST", " ", "note"),
        ("needs_correction", "ST", "", "note"),
    ],
)
def test_incomplete_decisions_are_refused(decision, reviewer, note, message):
    with pytest.raises(ValueError, match=message):
        app_logic.decision_entry("e1", decision, reviewer, note)


def test_each_example_gives_the_kind_of_answer_it_promises():
    runs = pd.read_csv(REPORTS / "details" / "answers_runs.csv")
    files = ("gold_dev.csv", "unanswerable_dev.csv")
    questions = pd.concat(pd.read_csv(PROJECT_ROOT / "data" / "eval" / f) for f in files)
    runs = runs.merge(questions[["qid", "question"]], on="qid")
    expected = {  # status, and whether the yellow box appears
        "Complete answer": ("answered", False),
        "Partial answer": ("answered", True),
        "Not covered": ("not_covered", False),
    }
    for _, name, _, question in app_logic.EXAMPLES:
        recorded = runs[runs["question"] == question]
        status, has_gaps = expected[name]
        assert len(recorded) == 3
        assert set(recorded["status"]) == {status}
        assert set(recorded["n_gaps"] > 0) == {has_gaps}


def test_the_page_from_question_to_decision(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(retrieve, "build_retriever", FakeRetriever)
    monkeypatch.setattr(generate, "get_backend", FakeBackend)
    monkeypatch.setattr(audit, "AUDIT_LOG", tmp_path / "audit.jsonl")
    decisions = tmp_path / "decisions.jsonl"
    monkeypatch.setattr(app_logic, "DECISION_LOG", decisions)

    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    assert any(generate.DISCLAIMER in c.value for c in at.caption)
    assert not (tmp_path / "audit.jsonl").exists()  # nothing is sent before a question

    def click(label):
        next(b for b in at.button if b.label == label).click().run()
        assert not at.exception

    click(app_logic.EXAMPLES[0][3])  # an example is sent with one click
    assert "Records may be signed electronically." in " ".join(m.value for m in at.markdown)
    assert any("P1" in e.label and "Cited" in e.label for e in at.expander)
    assert any("wet-ink" in w.value for w in at.warning)  # what is missing
    entry_id = audit.read_entries(tmp_path / "audit.jsonl")[0]["entry_id"]

    # An incomplete decision is refused and nothing is written.
    at.radio(key=f"choice_{entry_id}").set_value("rejected")
    at.text_input(key=f"reviewer_{entry_id}").input("ST")
    click("Save decision")
    assert any("Add a note" in e.value for e in at.error) and not decisions.exists()

    at.text_area(key=f"note_{entry_id}").input("Only covers the EU.")
    click("Save decision")
    assert not any(b.label == "Save decision" for b in at.button)

    # Changing it adds a second line; the first stays, and the question is not asked again.
    click("Change decision")
    at.radio(key=f"choice_{entry_id}").set_value("confirmed")
    at.text_input(key=f"reviewer_{entry_id}").input("ST")
    click("Save decision")
    assert [d["decision"] for d in audit.read_entries(decisions)] == ["rejected", "confirmed"]
    assert {d["entry_id"] for d in audit.read_entries(decisions)} == {entry_id}
    assert len(audit.read_entries(tmp_path / "audit.jsonl")) == 1

    # The other pages open, show every document, and the answer is still there on return.
    at.switch_page("app_pages/documents.py").run()
    shown = " ".join(m.value for m in at.markdown)
    docs = [d for group in app_logic.documents_by_topic().values() for d in group]
    assert not at.exception and all(d["title"] in shown for d in docs)
    at.switch_page("app_pages/how_to_use.py").run()
    assert not at.exception and "4. Decide" in [s.value for s in at.subheader]
    at.switch_page("app_pages/ask.py").run()
    assert "Records may be signed electronically." in " ".join(m.value for m in at.markdown)

    # A second question is added below the first; an empty one is not sent; a new chat is empty.
    at.chat_input[0].set_value("And in the US?").run()
    assert not at.exception and len(at.chat_message) == 2  # one message per answer
    questions = [entry["question"] for entry in audit.read_entries(tmp_path / "audit.jsonl")]
    shown = [text.value for text in at.markdown]
    assert len(questions) == 2 and all(question in shown for question in questions)
    at.chat_input[0].set_value("   ").run()
    assert len(audit.read_entries(tmp_path / "audit.jsonl")) == 2
    click("New chat")
    assert len(at.chat_message) == 0
