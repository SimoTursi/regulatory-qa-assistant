"""Append-only audit log: one JSON line per answer (NFR-02, NFR-05).

Each entry records what is needed to reconstruct and review an answer later (ALCOA+:
attributable, contemporaneous, original, accurate): the question, the retrieved chunks with
their IDs, document hash and scores, the model and backend, the prompt version and its hash,
the raw structured answer, the validation result, token usage, latency, the code version and
a UTC timestamp. Never logged: API keys or any credential.

The file is opened in append mode only, so earlier entries are never rewritten.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from regqa import generate
from regqa.evaluate import git_commit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIT_LOG = PROJECT_ROOT / "logs" / "audit.jsonl"


def build_entry(
    record: generate.AnswerRecord, retriever_name: str, backend, context: dict | None = None
) -> dict:
    """`context` tags the entry, e.g. {"source": "evaluation", "qid": "gcp-01", "repeat": 2}."""
    llm = record.llm
    validation = record.validation
    return {
        "entry_id": str(uuid.uuid4()),
        "context": context or {"source": "cli"},
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "question": record.question,
        "retriever": retriever_name,
        "retrieved": [
            {
                "passage_id": pid,
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "doc_sha256": row.get("doc_sha256", ""),
                "section": row["section"],
                "page_start": int(row["page_start"]),
                "page_end": int(row["page_end"]),
                "rank": int(row["rank"]),
                "score": float(row["score"]),
            }
            for pid, (_, row) in zip(record.id_map, record.passages.iterrows(), strict=True)
        ],
        "backend": llm.backend,
        "model_requested": backend.model,
        "model_returned": llm.model,
        "settings": backend.settings,
        "prompt_version": generate.PROMPT_VERSION,
        "prompt_sha256": generate.prompt_sha256(),
        "status": record.status,
        "answer": llm.answer.model_dump() if llm.answer else None,
        "validation": None
        if validation is None
        else {
            "ok": validation.ok,
            "invented_citations": validation.invented_citations,
            "uncited_statements": validation.uncited_statements,
            "inconsistent": validation.inconsistent,
        },
        "stop_reason": llm.stop_reason,
        "error": llm.error,
        "request_id": llm.request_id,
        "usage": {"input_tokens": llm.input_tokens, "output_tokens": llm.output_tokens},
        "latency_s": record.latency_s,
        "git_commit": git_commit(),
    }


def append(entry: dict, path: Path = AUDIT_LOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:  # append only, never "w"
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_entries(path: Path = AUDIT_LOG) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
