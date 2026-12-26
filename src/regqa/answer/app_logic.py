"""What the app does behind the screen, kept separate so it can be tested without a browser.

question -> search -> cited answer -> citation check -> audit log -> user decision
"""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from regqa.answer import audit, generate
from regqa.common import PROJECT_ROOT
from regqa.prepare import ingest

DECISION_LOG = PROJECT_ROOT / "logs" / "decisions.jsonl"
REPO_URL = "https://github.com/SimoTursi/regulatory-qa-assistant"
DECISIONS = {  # a person has the last word on every answer
    "confirmed": "Confirmed",
    "needs_correction": "Needs correction",
    "rejected": "Rejected",
}
DECISION_COLORS = {"confirmed": "green", "needs_correction": "orange", "rejected": "red"}
GAPS_TITLE = "Not covered by the passages found"
TOPIC_NAMES = {
    "gcp": "Clinical trials (GCP)",
    "csv_di": "Computerised systems and data integrity",
    "pv": "Pharmacovigilance",
    "gmp": "Manufacturing (GMP)",
    "submissions": "Submissions and labelling",
}
# One colour per topic, the same on every page.
TOPIC_COLORS = {
    "gcp": "blue",
    "csv_di": "violet",
    "pv": "red",
    "gmp": "orange",
    "submissions": "green",
}
TOPIC_MEANING = {
    "gcp": "How to plan and run studies on people, protecting them and the data.",
    "csv_di": "How to keep computer systems, electronic records and AI reliable and traceable.",
    "pv": "How to collect, report and assess the side effects of medicines.",
    "gmp": "How to make medicines with constant quality.",
    "submissions": "How to request approval and write the official product information.",
}
# One example per kind of answer: colour and name of the label, what appears, question.
# Each question gave this result in all its recorded runs (a test checks it).
EXAMPLES = (
    (
        "green",
        "Complete answer",
        "Every statement has its source.",
        "What are the two basic principles of quality risk management?",
    ),
    (
        "yellow",
        "Partial answer",
        "An answer, and a yellow box with what is missing.",
        "Can generative AI or LLMs be used in critical GMP applications under the draft Annex 22?",
    ),
    (
        "blue",
        "Not covered",
        "The 24 guidelines do not contain the answer.",
        "What is the acceptable intake limit for nitrosamine impurities?",
    ),
)


def run_question(
    question: str, retriever, backend, k: int = 5, log_path: Path | None = None
) -> tuple[generate.AnswerRecord, dict]:
    """Answer one question and log it; the entry_id links the later decision to this answer."""
    started = time.perf_counter()
    passages = retriever.search(question, k).reset_index(drop=True)
    record = generate.answer_from_passages(question, passages, backend)
    record.latency_s = round(time.perf_counter() - started, 3)
    entry = audit.build_entry(record, retriever.name, backend, {"source": "app"})
    audit.append(entry, log_path or audit.AUDIT_LOG)  # read at call time (tests redirect it)
    return record, entry


# --- What the screen shows -------------------------------------------------------------------------
def documents_by_topic() -> dict[str, list[dict]]:
    """The documents the assistant can read, grouped by topic (data/sources.csv)."""
    groups = {topic: [] for topic in TOPIC_NAMES}
    for source in ingest.load_sources():
        groups[source["topic"]].append(source)
    return groups


def statement_lines(record: generate.AnswerRecord) -> list[str]:
    """Each statement followed by the document, section and page it comes from."""
    lines = []
    for st in record.statements:
        refs = "; ".join(record.citation_label(c) for c in st.citations)
        lines.append(f"- {st.text}  \n  *[{refs}]*")
    return lines


def passage_cards(record: generate.AnswerRecord) -> list[dict]:
    """The retrieved passages in rank order, marking the ones the answer cites."""
    cited = {c for st in record.statements for c in st.citations}
    cards = []
    for pid, (_, row) in zip(record.id_map, record.passages.iterrows(), strict=True):
        section = f", section {row['section']}" if row["section"] else ""
        url, page = row.get("source_url", ""), int(row["page_start"])
        # Direct .pdf links open at the page; FDA links download the file instead.
        opens = url.lower().endswith(".pdf")
        cards.append(
            {
                "heading": f"{pid}: {generate.document_label(row)}{section}, "
                f"{generate.pages_label(row)}",
                "title": f"{row['title']} ({row.get('version', '')})",
                "text": row["text"],
                "cited": pid in cited,
                "link": f"{url}#page={page}" if url else "",
                "link_label": "Open the PDF at this page"
                if opens
                else f"Download the PDF (see page {page})",
            }
        )
    return cards


# --- The user's decision ---------------------------------------------------------------------------
def decision_entry(entry_id: str, decision: str, reviewer: str, note: str = "") -> dict:
    """One human decision about one logged answer. Raises ValueError with a message for the user.

    The reviewer is self-declared (the app has no login): this is a record, not an e-signature.
    """
    reviewer, note = reviewer.strip(), note.strip()
    if decision not in DECISIONS:
        raise ValueError("Choose a decision.")
    if not reviewer:
        raise ValueError("Enter your initials, so the decision can be attributed.")
    if decision != "confirmed" and not note:
        raise ValueError("Add a note that says what is wrong with the answer.")
    return {
        "decision_id": str(uuid.uuid4()),
        "entry_id": entry_id,  # the audit-log answer this decision is about
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "decision": decision,
        "reviewer": reviewer,
        "note": note,
    }


def append_decision(entry: dict, path: Path | None = None) -> None:
    """Append-only, like the audit log: a changed decision is a new line, the old one stays."""
    audit.append(entry, path or DECISION_LOG)


def current_decision(entry_id: str, path: Path | None = None) -> dict | None:
    """The latest decision about an answer, or None if nobody has reviewed it yet."""
    entries = audit.read_entries(path or DECISION_LOG)
    return next((e for e in reversed(entries) if e["entry_id"] == entry_id), None)
