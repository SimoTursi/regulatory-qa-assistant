"""Write a data quality report for the chunk table (reports/data_quality.md)."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from regqa.chunk import CHUNKER_VERSION, MAX_WORDS, OVERLAP_WORDS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "reports" / "data_quality.md"
SEED = 42
SHORT_CHUNK_WORDS = 30


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
        )  # fmt: skip
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no commit yet"


def md_table(df: pd.DataFrame) -> str:
    """Minimal markdown table (avoids an extra dependency)."""
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def quality_checks(chunks: pd.DataFrame) -> dict[str, int]:
    """Counts that should all be zero (except the informational ones)."""
    return {
        "duplicate chunk IDs": int(chunks["chunk_id"].duplicated().sum()),
        "empty chunks": int((chunks["n_words"] == 0).sum()),
        "chunks with page_start > page_end": int((chunks["page_start"] > chunks["page_end"]).sum()),
        "chunks over the word limit": int((chunks["n_words"] > MAX_WORDS).sum()),
        "exact duplicate texts (informational)": int(chunks["text"].duplicated().sum()),
        f"short chunks < {SHORT_CHUNK_WORDS} words (informational)": int(
            (chunks["n_words"] < SHORT_CHUNK_WORDS).sum()
        ),
    }


def write_report(chunks: pd.DataFrame, stats: pd.DataFrame, path: Path = REPORT_PATH) -> Path:
    n = len(chunks)
    words = chunks["n_words"]
    with_section = (chunks["section"] != "").mean() if n else 0.0

    per_doc = chunks.groupby("doc_id").agg(
        chunks=("chunk_id", "count"),
        median_words=("n_words", "median"),
        with_section=("section", lambda s: f"{(s != '').mean():.0%}"),
    )
    per_doc = (
        stats.set_index("doc_id")
        .join(per_doc)
        .reset_index()[
            ["doc_id", "pages", "pages_without_text", "words_extracted", "words_kept",
             "sections_detected", "chunks", "median_words", "with_section",
             "header_footer_lines", "toc_pages"]
        ]
    )  # fmt: skip
    per_doc["median_words"] = per_doc["median_words"].round(0).astype("Int64")

    by_topic = chunks.groupby("topic").agg(
        documents=("doc_id", "nunique"), chunks=("chunk_id", "count")
    )
    checks = quality_checks(chunks)

    samples = chunks.groupby("doc_id", group_keys=False).sample(n=1, random_state=SEED)
    sample_md = "\n\n".join(
        f"**{r.chunk_id}** · section `{r.section or '—'}` · heading: {r.heading[:80] or '—'} · "
        f"pages {r.page_start}–{r.page_end} · {r.n_words} words\n\n> {r.text[:400]}…"
        for r in samples.itertuples()
    )

    report = f"""# Data quality report: extraction and chunking

Generated: {datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")} · code version (git): `{git_commit()}` ·
chunker version: `{CHUNKER_VERSION}` · max words per chunk: {MAX_WORDS} · overlap: {OVERLAP_WORDS} words ·
sample seed: {SEED}

## Summary

- **{stats["doc_id"].nunique()} documents**, {int(stats["pages"].sum())} pages,
  {int(stats["words_extracted"].sum()):,} words extracted, {int(stats["words_kept"].sum()):,} kept after cleaning
  ({stats["words_kept"].sum() / max(stats["words_extracted"].sum(), 1):.1%}).
- **{n} chunks**. Words per chunk: min {int(words.min())}, median {int(words.median())},
  90th percentile {int(words.quantile(0.9))}, max {int(words.max())}.
- **{with_section:.0%} of chunks have a detected section number**; the rest come from front matter,
  unnumbered documents or text before the first heading.
- Pages with almost no extractable text: {int(stats["pages_without_text"].sum())}
  (a scanned page would need OCR, which is out of scope).

## Checks

{md_table(pd.DataFrame(list(checks.items()), columns=["check", "count"]))}

## Chunks by topic

{md_table(by_topic.reset_index())}

## Per document

{md_table(per_doc)}

`words_kept` excludes repeated headers/footers, page numbers and table-of-contents pages.

## Random sample (one chunk per document, for manual inspection)

{sample_md}

## Known limits

- **Tables** are extracted as plain text, row by row; their structure is lost (e.g. ICH Q7 Table 1).
- **Section detection is rule-based** (numbering patterns such as `4.2`, `VI.C.1.2`, `Q3`, `A.`);
  it can miss unnumbered headings or, rarely, take a numbered list item for a section.
- **Page numbers are physical PDF pages**, which can differ from the number printed on the page.
- **Footnote markers** stay attached to words (e.g. `activities21`) and footnote text appears where it
  is printed on the page.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    return path
