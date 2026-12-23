"""Logic behind the Streamlit app (step 6), kept out of the UI file so it can be unit-tested.

The app is a thin layer over the same live flow as the CLI (docs/architecture_flow.md, flow A):
question -> router label -> hybrid retrieval -> answer with citations -> validation -> audit log.
Here we add only what a screen needs: readable topic names, passage cards with links that open
the PDF at the cited page, and a feedback log.

Router (decision 2026-12-23, step 5d): a topic label and an out-of-scope warning. The topic filter
is off by default because it did not change retrieval on the gold dev set; the app offers it as an
experimental switch, and the audit log records whether it was used.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from regqa import audit, generate
from regqa.routing import RouteDecision, RoutedRetriever

FEEDBACK_LOG = audit.PROJECT_ROOT / "logs" / "feedback.jsonl"
REPO_URL = "https://github.com/SimoTursi/regulatory-qa-assistant"
RATINGS = ("useful", "not_useful")
TOPIC_NAMES = {
    "gcp": "Clinical trials (GCP)",
    "csv_di": "Computerised systems & data integrity",
    "pv": "Pharmacovigilance",
    "gmp": "Manufacturing (GMP)",
    "submissions": "Submissions & labelling",
    "out_of_scope": "Outside the covered topics",
}
EXAMPLES = (  # from the gold dev set and the unanswerable set: one per kind of behaviour
    "Can we sign GMP records electronically instead of by hand in the EU?",
    "Our CRO wants to do source data verification remotely. Is that acceptable?",
    "Do we have to report a case of lack of efficacy as an ICSR?",
    "What is the acceptable intake limit for nitrosamine impurities?",
    "What is the current share price of Novo Nordisk?",
)


@dataclass
class TopicView:
    """What the screen says about the router's decision."""

    text: str
    confident: bool
    warning: str = ""


def topic_view(decision: RouteDecision) -> TopicView:
    name = TOPIC_NAMES.get(decision.label, decision.label)
    pct = f"{decision.confidence:.0%}"
    confident = decision.confidence >= decision.threshold
    if decision.out_of_scope_warning:
        return TopicView(
            f"{name} (router confidence {pct})",
            True,
            "This question looks outside the regulatory topics covered by the documents. "
            "The assistant still searched them, but expect a 'not covered' answer.",
        )
    if confident:
        return TopicView(f"{name} (router confidence {pct})", True)
    return TopicView(f"Uncertain: best guess {name} ({pct})", False)


def pdf_link(url: str, page: int) -> str:
    """Link that opens a PDF at a page in most browsers' built-in viewers (#page=N)."""
    return f"{url}#page={int(page)}" if url else ""


def link_label(url: str, page: int) -> str:
    """Honest button text: direct .pdf links open at the page; FDA '/download' links usually
    download the file instead, so the page is given as text."""
    if url.lower().split("#")[0].endswith(".pdf"):
        return "Open the source PDF at this page"
    return f"Download the source PDF (see p. {int(page)})"


def cited_ids(record: generate.AnswerRecord) -> set[str]:
    return {c for st in record.statements for c in st.citations}


def passage_cards(record: generate.AnswerRecord) -> list[dict]:
    """One card per retrieved passage, in rank order, marking the ones the answer cites."""
    cited = cited_ids(record)
    cards = []
    for pid, (_, row) in zip(record.id_map, record.passages.iterrows(), strict=True):
        cards.append(
            {
                "pid": pid,
                "document": generate.document_label(row),
                "title": row["title"],
                "version": row.get("version", ""),
                "section": row["section"] or "",
                "pages": generate.pages_label(row),
                "link": pdf_link(row.get("source_url", ""), row["page_start"]),
                "link_label": link_label(row.get("source_url", ""), row["page_start"]),
                "text": row["text"],
                "rank": int(row["rank"]),
                "cited": pid in cited,
            }
        )
    return cards


def statement_lines(record: generate.AnswerRecord) -> list[str]:
    """Markdown bullets: each statement followed by its resolved citations."""
    lines = []
    for st in record.statements:
        refs = "; ".join(record.citation_label(c) for c in st.citations)
        lines.append(f"- {st.text}  \n  *[{refs}]*")
    return lines


def unfiltered(decision: RouteDecision) -> RouteDecision:
    """Same label and confidence, but no document restriction (the default in the app)."""
    return replace(decision, filtered=False, allowed_doc_ids=[])


def run_question(
    question: str,
    routed: RoutedRetriever,
    backend,
    k: int = 5,
    use_filter: bool = False,
    log_path: Path | None = None,
) -> tuple[generate.AnswerRecord, RouteDecision, dict]:
    """Live flow steps 1-8 for one question; returns the record, the router decision and the
    audit entry (its entry_id links later feedback to this answer)."""
    started = time.perf_counter()
    decision = routed.router.decide(question)
    applied = decision if use_filter else unfiltered(decision)
    passages = routed.search_with(question, applied, k).reset_index(drop=True)
    record = generate.answer_from_passages(question, passages, backend)
    record.latency_s = round(time.perf_counter() - started, 3)
    retriever_name = routed.name if applied.filtered else routed.base.name
    context = {"source": "app", "routing": applied.to_dict(), "topic_filter_on": use_filter}
    entry = audit.build_entry(record, retriever_name, backend, context)
    audit.append(entry, log_path or audit.AUDIT_LOG)  # read at call time (tests redirect it)
    return record, decision, entry


def feedback_entry(entry_id: str, rating: str, comment: str = "") -> dict:
    if rating not in RATINGS:
        raise ValueError(f"rating must be one of {RATINGS}")
    return {
        "feedback_id": str(uuid.uuid4()),
        "entry_id": entry_id,  # the audit-log answer this feedback is about
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "rating": rating,
        "comment": comment.strip(),
    }


def append_feedback(entry: dict, path: Path | None = None) -> None:
    """Append-only, like the audit log: feedback never edits an answer's entry."""
    path = path or FEEDBACK_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_assistant() -> RoutedRetriever:
    """Hybrid retriever + router, one copy of the embedding model (heavy: cache it in the app)."""
    from regqa.routing import build_routed_retriever

    return build_routed_retriever()


def passages_table(cards: list[dict]) -> pd.DataFrame:
    """Compact overview of the retrieved passages, for a table under the cards."""
    return pd.DataFrame(
        [
            {
                "ID": c["pid"],
                "Cited": "yes" if c["cited"] else "",
                "Document": c["document"],
                "Section": c["section"],
                "Pages": c["pages"],
            }
            for c in cards
        ]  # fmt: skip
    )


# --- Dashboard: headline numbers read from the saved reports (never typed by hand) ---------------
REPORTS = audit.PROJECT_ROOT / "reports"


@dataclass
class Metric:
    label: str
    value: str
    detail: str  # one plain sentence for a non-technical reader
    source: str  # report the number comes from


def _read(path: Path) -> dict | None:
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def dashboard_metrics(reports: Path = REPORTS) -> list[Metric]:
    """The four numbers a first-time reader needs; a missing report just drops its tile."""
    out = []
    ret = _read(reports / "retrieval" / "hybrid_gold_dev.json")
    if ret:
        m = ret["metrics"]
        n = m["n_questions"]
        out.append(Metric(
            "Right passage found", f"{round(m['hit@5'] * n)} / {n}",
            f"Development questions where the right source passage was among the 5 given to the model "
            f"(top 10: {round(m['hit@10'] * n)}).",
            "reports/retrieval/retrieval_comparison.md",
        ))  # fmt: skip
    ans = _read(reports / "answers" / f"answers_dev_p{generate.PROMPT_VERSION}.json")
    if ans:
        s = ans["summary"]
        out.append(Metric(
            "Invented citations", f"{s['validation']['invented_citations']} / {s['n_calls']}",
            "Answers citing a passage that was not retrieved (checked by code on every answer).",
            f"reports/answers/answers_dev_p{generate.PROMPT_VERSION}.md",
        ))  # fmt: skip
        u = s["unanswerable"]["correct_refusal"]
        b = s["baseline_no_retrieval"]["unanswerable_correct_refusal"]
        out.append(Metric(
            "Says \"not covered\" when it should", f"{u:.0%}",
            f"Unanswerable questions correctly declined (the same model without documents: "
            f"{b:.0%}).",
            f"reports/answers/answers_dev_p{generate.PROMPT_VERSION}.md",
        ))  # fmt: skip
    judge = _read(reports / "answers" / f"judge_p{generate.PROMPT_VERSION}.json")
    if judge:
        v = judge["summary"]["statement_verdicts"]
        n = judge["summary"]["n_statements"]
        out.append(Metric(
            "Statements backed by their source", f"{v.get('supported', 0)} / {n}",
            "Checked by a second model (same family: an upper bound until the human review).",
            f"reports/answers/judge_p{generate.PROMPT_VERSION}.md",
        ))  # fmt: skip
    return out
