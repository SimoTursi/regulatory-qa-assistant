"""Ask one question from the command line: retrieve, generate a cited answer, log it.

Usage:
    python -m regqa.ask "Can we sign GMP records electronically in the EU?"
    python -m regqa.ask --k 8 --retriever bm25 "..."
    python -m regqa.ask --router "..."      # hybrid search + topic router (step 5d)
"""

from __future__ import annotations

import argparse
import textwrap

from regqa import audit, generate
from regqa.retrieve import DEFAULT_RETRIEVER, RETRIEVERS, build_retriever


def print_record(record: generate.AnswerRecord) -> None:
    print(f"\nQuestion: {record.question}\n")
    print("Answer:")
    print(record.render())
    if record.validation and not record.validation.ok:
        v = record.validation
        print(
            f"\n[validation failed] invented citations: {v.invented_citations}, "
            f"uncited statements: {v.uncited_statements}, inconsistent: {v.inconsistent}"
        )
    print("\nRetrieved passages (verify the answer here):")
    for pid, row in zip(record.id_map, record.passages.itertuples(), strict=True):
        section = f" · section {row.section}" if row.section else ""
        print(f"\n[{pid}] {row.title} ({row.version}){section} · {generate.pages_label(row)}")
        print(f"     {row.source_url}")
        snippet = textwrap.shorten(row.text, width=300, placeholder=" ...")
        print(textwrap.indent(textwrap.fill(snippet, width=96), "     "))
    llm = record.llm
    print(
        f"\n{llm.backend}/{llm.model} · {llm.input_tokens} input + {llm.output_tokens} output "
        f"tokens · {record.latency_s:.1f} s"
    )
    print(f"\n{generate.DISCLAIMER}")


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv(audit.PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Ask the regulatory Q&A assistant.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=5, help="passages given to the model")
    parser.add_argument("--retriever", default=DEFAULT_RETRIEVER, choices=RETRIEVERS)
    parser.add_argument(
        "--router", action="store_true", help="route the question by topic first (hybrid only)"
    )
    args = parser.parse_args(argv)

    if args.router:
        from regqa.routing import build_routed_retriever

        if args.retriever != "hybrid":
            parser.error("--router works with the hybrid retriever only")
        retriever = build_routed_retriever()
    else:
        retriever = build_retriever(args.retriever)
    backend = generate.get_backend()
    record = generate.answer_question(args.question, retriever, backend, k=args.k)
    decision = getattr(retriever, "last_decision", None)
    context = {"source": "cli", "routing": decision.to_dict()} if decision else None
    audit.append(audit.build_entry(record, retriever.name, backend, context))
    if decision:
        print(f"\n{decision.message()}")
    print_record(record)
    print(f"Logged to {audit.AUDIT_LOG.relative_to(audit.PROJECT_ROOT)}")
    return 0 if record.status in ("answered", "not_covered") else 2


if __name__ == "__main__":
    raise SystemExit(main())
