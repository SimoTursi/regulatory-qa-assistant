"""App logic (step 6) and a smoke test of the Streamlit screen, with fakes: no model, no API."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regqa import app_logic, audit
from regqa.generate import LLMResult, ModelAnswer, Statement
from regqa.routing import QuestionRouter, RoutedRetriever

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"

CHUNKS = pd.DataFrame(
    {
        "chunk_id": ["annex11::0010", "part11::0003", "e6::0001"],
        "doc_id": ["ec_gmp_annex11", "part11", "ich_e6r3"],
        "doc_sha256": ["aaa", "bbb", "ccc"],
        "topic": ["csv_di", "csv_di", "gcp"],
        "title": ["EU GMP Annex 11", "FDA Part 11 guidance", "ICH E6(R3)"],
        "issuer": ["EC", "FDA", "ICH"],
        "version": ["2011", "2003", "2025"],
        "status": ["final", "final", "final"],
        "section": ["14", "", "2.1"],
        "page_start": [4, 7, 3],
        "page_end": [4, 8, 3],
        "text": ["Records may be signed electronically.", "Part 11 scope.", "Consent first."],
        "source_url": ["https://example.org/a11.pdf", "https://example.org/p11.pdf", ""],
    }
)


class FakeClassifier:
    classes_ = np.array(["csv_di", "gcp", "out_of_scope"])

    def predict_proba(self, X):
        return np.array([[0.1, 0.1, 0.8]]) if X[0, 0] else np.array([[0.85, 0.1, 0.05]])


class FakeBase:
    name = "fake_hybrid"
    chunks = CHUNKS

    def scores(self, query):
        return np.array([0.9, 0.5, 0.7])  # the GCP chunk is 2nd unless filtered out


class FakeBackend:
    name = "fake"
    model = "fake-model"
    settings = {}

    def generate(self, system, user):
        answer = ModelAnswer(
            status="answered",
            statements=[Statement(text="Records may be signed electronically.", citations=["P1"])],
            gaps=["Nothing about wet-ink signatures."],
        )
        return LLMResult(answer, "end_turn", self.model, self.name, 100, 20, "req_1")


def encode(question):
    return np.array([1.0 if "pizza" in question else 0.0])


def routed():
    router = QuestionRouter(
        FakeClassifier(), encode, {"csv_di": ["ec_gmp_annex11", "part11"], "gcp": ["ich_e6r3"]}
    )
    return RoutedRetriever(FakeBase(), router)


def test_run_question_logs_routing_without_filter_by_default(tmp_path):
    log = tmp_path / "audit.jsonl"
    record, decision, entry = app_logic.run_question(
        "sign records?", routed(), FakeBackend(), k=3, log_path=log
    )
    assert decision.label == "csv_di" and decision.filtered  # router was sure...
    assert list(record.passages["chunk_id"]) == ["annex11::0010", "e6::0001", "part11::0003"]
    logged = audit.read_entries(log)[0]  # ...but the filter was off, and the log says so
    assert logged["context"]["routing"]["filtered"] is False
    assert logged["context"]["topic_filter_on"] is False
    assert logged["retriever"] == "fake_hybrid"
    assert logged["entry_id"] == entry["entry_id"]


def test_run_question_with_filter_keeps_topic_documents(tmp_path):
    record, _, entry = app_logic.run_question(
        "sign records?", routed(), FakeBackend(), k=3, use_filter=True,
        log_path=tmp_path / "a.jsonl",
    )  # fmt: skip
    assert list(record.passages["doc_id"]) == ["ec_gmp_annex11", "part11"]
    assert "router" in entry["retriever"] and entry["context"]["routing"]["filtered"] is True


def test_topic_view_labels():
    r = routed().router
    sure = app_logic.topic_view(r.decide("sign records?"))
    assert sure.confident and sure.text.startswith("Computerised systems") and not sure.warning
    oos = app_logic.topic_view(r.decide("pizza near me"))
    assert oos.warning and "Outside" in oos.text
    unsure = app_logic.topic_view(r.decide("sign records?", threshold=0.9))
    assert not unsure.confident and unsure.text.startswith("Uncertain")


def test_passage_cards_mark_cited_and_link_to_page(tmp_path):
    record, _, _ = app_logic.run_question(
        "q", routed(), FakeBackend(), k=3, log_path=tmp_path / "a.jsonl"
    )
    cards = app_logic.passage_cards(record)
    assert [c["cited"] for c in cards] == [True, False, False]
    assert cards[0]["link"] == "https://example.org/a11.pdf#page=4"
    assert cards[1]["link"] == ""  # no URL -> no link, never a broken one
    assert cards[0]["link_label"] == "Open the source PDF at this page"
    assert app_logic.link_label("https://www.fda.gov/media/119267/download", 8) == (
        "Download the source PDF (see p. 8)"
    )
    assert "section 14" in app_logic.statement_lines(record)[0]
    assert list(app_logic.passages_table(cards)["Cited"]) == ["yes", "", ""]


def test_feedback_is_appended_and_linked(tmp_path):
    path = tmp_path / "feedback.jsonl"
    app_logic.append_feedback(app_logic.feedback_entry("e1", "useful", " good "), path)
    app_logic.append_feedback(app_logic.feedback_entry("e2", "not_useful"), path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["entry_id"] for r in rows] == ["e1", "e2"]
    assert rows[0]["comment"] == "good"
    with pytest.raises(ValueError):
        app_logic.feedback_entry("e3", "meh")


def test_dashboard_metrics_from_reports(tmp_path):
    (tmp_path / "retrieval").mkdir()
    (tmp_path / "retrieval" / "hybrid_gold_dev.json").write_text(
        json.dumps({"metrics": {"hit@5": 0.5, "hit@10": 0.75, "n_questions": 4}})
    )
    metrics = app_logic.dashboard_metrics(tmp_path)  # answers/judge reports missing: no tiles
    assert [(m.label, m.value) for m in metrics] == [("Right passage found", "2 / 4")]
    assert "top 10: 3" in metrics[0].detail


def test_streamlit_app(tmp_path, monkeypatch):
    """FR-05 / FR-08 / NFR-10: one page with the disclaimer, the life-science areas, the GitHub
    link, a live answer with its passages, and feedback. Runs the real app file with the model,
    the API and the chunk table replaced by fakes."""
    from streamlit.testing.v1 import AppTest

    from regqa import generate, retrieve

    monkeypatch.setattr(retrieve, "load_chunks", lambda *a, **kw: CHUNKS)
    monkeypatch.setattr(app_logic, "load_assistant", routed)
    monkeypatch.setattr(generate, "get_backend", lambda *a, **kw: FakeBackend())
    monkeypatch.setattr(audit, "AUDIT_LOG", tmp_path / "audit.jsonl")
    monkeypatch.setattr(app_logic, "FEEDBACK_LOG", tmp_path / "feedback.jsonl")

    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    assert len(at.tabs) == 0  # a single page
    assert any(generate.DISCLAIMER in c.value for c in at.caption)
    assert not (tmp_path / "audit.jsonl").exists()  # nothing is sent or logged before a question
    assert len(at.sidebar) == 0  # everything is on the page itself
    footer = next(h.proto.body for h in at.get("html") if 'class="footer"' in h.proto.body)
    assert app_logic.REPO_URL in footer and "not regulatory or legal advice" in footer

    at.text_area(key="question").input("Can we sign records electronically?").run()
    next(b for b in at.button if b.label == "Ask").click().run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Records may be signed electronically." in text
    assert any("P1" in e.label and "cited" in e.label for e in at.expander)

    # FR-08: a click on "Useful" appends one feedback line linked to the logged answer.
    next(b for b in at.button if b.label == "Useful").click().run()
    assert not at.exception
    assert any("feedback was saved" in s.value for s in at.success)
    feedback = [json.loads(x) for x in (tmp_path / "feedback.jsonl").read_text().splitlines()]
    logged = audit.read_entries(tmp_path / "audit.jsonl")
    assert len(feedback) == 1 and feedback[0]["entry_id"] == logged[0]["entry_id"]


def test_repo_link_points_to_the_project():
    assert app_logic.REPO_URL.startswith("https://github.com/") and "regulatory-qa-assistant" in (
        app_logic.REPO_URL
    )
