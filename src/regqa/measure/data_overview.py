"""Describe the data: what is in the library, how balanced it is, and where the search struggles.

Usage:
    python -m regqa.measure.data_overview

Three questions, each answered with one SQL query (SQLite, in memory) and one plain sentence.
Input: the passage table and the saved search results. No model, no API.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from regqa.answer.retrieve import load_chunks
from regqa.common import PROJECT_ROOT, REPORTS
from regqa.measure import plots

SOURCES = PROJECT_ROOT / "data" / "sources.csv"
RANKS = REPORTS / "details" / "search_generated_ranks.csv"
TOPICS = {
    "csv_di": "Computerised systems",
    "gcp": "Clinical trials (GCP)",
    "gmp": "Manufacturing (GMP)",
    "pv": "Pharmacovigilance",
    "submissions": "Submissions",
}

QUERIES = {
    "issuers": """
        SELECT s.issuer,
               COUNT(DISTINCT s.doc_id) AS documents,
               COUNT(*)                 AS passages,
               ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM passages), 1) AS share_pct
        FROM passages p JOIN sources s ON s.doc_id = p.doc_id
        GROUP BY s.issuer
        ORDER BY passages DESC""",
    "documents": """
        SELECT s.short_name AS document,
               s.topic,
               COUNT(*) AS passages,
               ROUND(100.0 * SUM(COUNT(*)) OVER (ORDER BY COUNT(*) DESC, s.doc_id)
                     / SUM(COUNT(*)) OVER (), 1) AS cumulative_pct
        FROM passages p JOIN sources s ON s.doc_id = p.doc_id
        GROUP BY s.doc_id, s.short_name, s.topic
        ORDER BY passages DESC, s.doc_id""",
    "search": """
        WITH size AS (SELECT topic, COUNT(*) AS passages FROM passages GROUP BY topic)
        SELECT r.topic,
               size.passages,
               COUNT(*) AS questions,
               SUM(CASE WHEN r.hybrid <= 5 THEN 1 ELSE 0 END) AS found_in_top_5,
               ROUND(100.0 * SUM(CASE WHEN r.hybrid <= 5 THEN 1 ELSE 0 END) / COUNT(*), 1)
                   AS found_pct
        FROM ranks r JOIN size ON size.topic = r.topic
        GROUP BY r.topic, size.passages
        ORDER BY found_pct""",
}


def run_queries(
    passages: pd.DataFrame, sources: pd.DataFrame, ranks: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    con = sqlite3.connect(":memory:")
    try:
        passages[["chunk_id", "doc_id", "topic"]].to_sql("passages", con, index=False)
        sources[["doc_id", "short_name", "topic", "issuer"]].to_sql("sources", con, index=False)
        ranks[["qid", "topic", "hybrid"]].to_sql("ranks", con, index=False)
        return {name: pd.read_sql_query(sql, con) for name, sql in QUERIES.items()}
    finally:
        con.close()


def table(df: pd.DataFrame) -> list[str]:
    head = "| " + " | ".join(c.replace("_", " ") for c in df.columns) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return [head, "|---" * len(df.columns) + "|", *rows]


def report_markdown(t: dict[str, pd.DataFrame], images: list[str]) -> str:
    docs, issuers = t["documents"], t["issuers"]
    search = t["search"].assign(topic=t["search"]["topic"].map(TOPICS))
    total, first, worst = int(docs["passages"].sum()), docs.iloc[0], search.iloc[0]
    half = int((docs["cumulative_pct"] < 50).sum()) + 1
    lines = [
        "# Data overview",
        "",
        f"{len(docs)} documents, {total:,} passages. Each table below is one SQL query in "
        "[`data_overview.py`](../src/regqa/data_overview.py).",
        "",
        "## 1. Who wrote the guidelines?",
        "",
        f"{issuers.iloc[0]['issuer']} contributes the most passages "
        f"({issuers.iloc[0]['share_pct']}%).",
        "",
        *table(issuers),
        "",
        "## 2. Is the library balanced?",
        "",
        f"No. {half} of {len(docs)} documents hold at least half of the passages, and {first['document']} "
        f"alone holds {first['passages']} ({first['passages'] / total:.0%}). Long documents have "
        "more chances to appear in the results.",
        "",
        images[0],
        "",
        *table(docs.assign(topic=docs["topic"].map(TOPICS))),
        "",
        "## 3. Where does the search struggle?",
        "",
        f"The lowest result is {worst['topic']}: {worst['found_in_top_5']} of "
        f"{worst['questions']} development questions with the right passage in the top 5.",
        "",
        images[1],
        "",
        *table(search),
        "",
        "With about 40 questions per topic these differences are indicative. The table shows "
        "where to look first, not why it happens.",
    ]
    return "\n".join(lines) + "\n"


def draw(t: dict[str, pd.DataFrame], folder: Path) -> list[Path]:
    docs, search = t["documents"], t["search"]
    fig, ax = plots.plt.subplots(figsize=(8, 6.5))
    plots.hbars(
        ax, docs["document"], docs["passages"], plots.BLUE, "{:.0f}", float(docs["passages"].max())
    )
    ax.set_xlabel("Passages")
    plots.title(fig, "A few long documents dominate the library")
    first = plots.save(fig, folder / "data_passages_per_document.png")

    fig, ax = plots.plt.subplots(figsize=(8, 3))
    names = [f"{TOPICS[r.topic]} ({r.passages} passages)" for r in search.itertuples()]
    plots.hbars(ax, names, search["found_pct"], plots.BLUE, "{:.0f}%", 100)
    ax.set_xlabel("Development questions with the right passage in the top 5")
    plots.title(fig, "Where the search finds the right passage, by topic")
    return [first, plots.save(fig, folder / "data_search_by_topic.png")]


def main() -> int:
    tables = run_queries(load_chunks(), pd.read_csv(SOURCES), pd.read_csv(RANKS))
    figures = draw(tables, REPORTS / "figures")
    alts = ("passages per document", "search result by topic")
    images = [plots.md_image(p, REPORTS, a) for p, a in zip(figures, alts, strict=True)]
    report = report_markdown(tables, images)
    (REPORTS / "data_overview.md").write_text(report, "utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
