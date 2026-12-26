import pandas as pd

from regqa.measure import data_overview as do

PASSAGES = pd.DataFrame(
    {
        "chunk_id": list("abcdef"),
        "doc_id": ["x", "x", "x", "x", "y", "z"],
        "topic": ["pv", "pv", "pv", "pv", "gcp", "gcp"],
    }
)
SOURCES = pd.DataFrame(
    {
        "doc_id": ["x", "y", "z"],
        "short_name": ["X", "Y", "Z"],
        "topic": ["pv", "gcp", "gcp"],
        "issuer": ["EMA", "ICH", "ICH"],
    }
)
RANKS = pd.DataFrame(
    {"qid": list("1234"), "topic": ["pv", "pv", "gcp", "gcp"], "hybrid": [None, 5, 1, 6]}
)


def test_queries_count_shares_and_misses():
    t = do.run_queries(PASSAGES, SOURCES, RANKS)
    assert t["issuers"].to_dict("list") == {
        "issuer": ["EMA", "ICH"], "documents": [1, 2], "passages": [4, 2],
        "share_pct": [66.7, 33.3],
    }  # fmt: skip
    assert t["documents"]["cumulative_pct"].tolist() == [66.7, 83.3, 100.0]
    # a missing rank (not found) and rank 6 are both misses
    assert t["search"].set_index("topic")["found_in_top_5"].to_dict() == {"pv": 1, "gcp": 1}


def test_report_and_figures(tmp_path):
    t = do.run_queries(PASSAGES, SOURCES, RANKS)
    assert all(p.exists() for p in do.draw(t, tmp_path))
    text = do.report_markdown(t, ["![a](a.png)", "![b](b.png)"])
    assert "1 of 3 documents hold at least half of the passages, and X alone holds 4 (67%)" in text
