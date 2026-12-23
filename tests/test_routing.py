"""Router in the live flow (step 5d): decisions, score masking, evaluation summary, report."""

import numpy as np
import pandas as pd
import pytest

from regqa import routing

CHUNKS = pd.DataFrame(
    {
        "chunk_id": ["a::1", "a::2", "b::1", "c::1"],
        "doc_id": ["gcp_doc", "gcp_doc", "gmp_doc", "pv_doc"],
        "topic": ["gcp", "gcp", "gmp", "pv"],
        "text": ["consent trial", "monitoring trial", "batch release", "adverse reaction"],
    }
)


class FakeClassifier:
    """Probabilities chosen by keyword, so each test controls label and confidence."""

    classes_ = np.array(["gcp", "gmp", "out_of_scope", "pv"])

    def predict_proba(self, X):
        code = int(X[0, 0])
        table = {
            0: [0.9, 0.05, 0.02, 0.03],  # sure: gcp
            1: [0.4, 0.35, 0.1, 0.15],  # unsure
            2: [0.05, 0.05, 0.85, 0.05],  # sure: out of scope
        }
        return np.array([table[code]])


def encode(question: str) -> np.ndarray:
    code = 2 if "pizza" in question else 1 if "maybe" in question else 0
    return np.array([code, 0.0])


class FakeBase:
    """Scores favour the GMP chunk, so a GCP filter visibly changes the top results."""

    name = "fake"
    chunks = CHUNKS

    def scores(self, query):
        return np.array([0.2, 0.1, 0.9, 0.5])


def router(threshold=0.6):
    return routing.QuestionRouter(
        FakeClassifier(), encode, routing.topic_documents(CHUNKS), threshold
    )


def test_topic_documents_from_chunks():
    assert routing.topic_documents(CHUNKS) == {
        "gcp": ["gcp_doc"],
        "gmp": ["gmp_doc"],
        "pv": ["pv_doc"],
    }


def test_sure_topic_filters_to_its_documents():
    d = router().decide("consent question")
    assert d.label == "gcp" and d.filtered and d.allowed_doc_ids == ["gcp_doc"]
    assert not d.out_of_scope_warning
    assert "limited" in d.message()


def test_unsure_router_searches_everything():
    d = router().decide("maybe consent")
    assert d.label == "gcp" and not d.filtered and d.allowed_doc_ids == []
    assert "all documents" in d.message()


def test_out_of_scope_warns_but_never_filters():
    d = router().decide("best pizza in town")
    assert d.label == "out_of_scope" and d.out_of_scope_warning and not d.filtered


def test_threshold_override():
    assert router().decide("maybe consent", threshold=0.3).filtered


def test_routed_search_masks_other_topics():
    routed = routing.RoutedRetriever(FakeBase(), router())
    result = routed.search("consent question", k=3)
    # Only the 2 GCP chunks remain: masked chunks never fill the top k.
    assert list(result["chunk_id"]) == ["a::1", "a::2"]
    assert routed.last_decision.filtered
    assert "router" in routed.name


def test_unsure_routed_search_equals_base_search():
    routed = routing.RoutedRetriever(FakeBase(), router())
    result = routed.search("maybe consent", k=3)
    assert list(result["chunk_id"]) == ["b::1", "c::1", "a::1"]
    assert not routed.last_decision.filtered


def test_decision_to_dict_is_json_ready():
    d = router().decide("consent question").to_dict()
    assert d["label"] == "gcp" and d["confidence"] == 0.9 and d["filtered"] is True


def table_fixture():
    t = pd.DataFrame(
        {
            "qid": ["q1", "q2", "q3"],
            "topic": ["gcp", "gmp", "pv"],
            "predicted": ["gcp", "gcp", "pv"],
            "confidence": [0.9, 0.7, 0.4],
            "rank_without": [3.0, 2.0, np.nan],
        }
    )
    for th in routing.SENSITIVITY:
        t[f"filtered@{th}"] = [True, 0.7 >= th, 0.4 >= th]
        t[f"rank@{th}"] = [1.0, np.nan if 0.7 >= th else 2.0, np.nan]
    return t


def test_summarise_routing_counts_wins_and_losses():
    s = routing.summarise_routing(table_fixture())
    assert s["without_router"]["hit@5"] == 2
    v = s["threshold_0.6"]
    assert v["filtered"] == 2 and v["filtered_right_topic"] == 1 and v["filtered_wrong_topic"] == 1
    assert v["hit@1"] == 1 and v["hit@5"] == 1
    assert v["rank_better"] == 1 and v["rank_worse"] == 1
    assert v["lost_from_top5"] == 1 and v["gained_into_top5"] == 0


def test_mrr_counts_misses_as_zero():
    assert routing.mrr(pd.Series([1.0, 2.0, np.nan, np.nan])) == pytest.approx(0.375)


def test_report_markdown_has_headline_and_rows():
    t = table_fixture()
    s = routing.summarise_routing(t)
    oos = pd.DataFrame(
        [
            {
                "qid": "oos-01",
                "category": "out_of_scope",
                "predicted": "out_of_scope",
                "confidence": 0.9,
                "warning": True,
                "filtered": False,
            }
        ]  # fmt: skip
    )
    md = routing.report_markdown(s, t, oos, {"git_commit": "abc"}, ["![x](figures/x.png)"])
    assert "Without router" in md and "q2" in md and "oos-01" in md
    assert "not used to choose" in md


def test_routing_figures_are_written(tmp_path):
    from regqa import router_plots

    paths = router_plots.make_routing_figures(routing.summarise_routing(table_fixture()), tmp_path)
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
