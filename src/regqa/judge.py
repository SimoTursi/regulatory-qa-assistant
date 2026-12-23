"""LLM judge for answer faithfulness (step 4b, part 2).

Usage:
    python -m regqa.judge                    # judge the latest evaluation run (repeat 1)
    python -m regqa.judge --agreement        # compare the judge with Simone's manual review

The judge works offline on the audit log: it never touches the live flow. For every answered
question of an evaluation run it receives the question, the statements of the answer, the
passages they cite (full text) and, for answerable questions, the gold evidence quote.
It returns:
- for each statement: supported / partially_supported / not_supported, with a short reason;
- for the whole answer: whether it is consistent with the gold evidence.

Judge model: Claude Haiku 5.5 (Simone's choice, for cost), the same model that wrote the
answers. Known risk: a model judging its own output may be too lenient. Mitigations: a separate
prompt that sees no generation rules, higher effort, strict definitions, and a manual review of
a random sample by Simone, written *before* he sees the judge's verdicts, to measure agreement.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from regqa import audit, generate
from regqa.evaluate import git_commit
from regqa.evaluate_answers import REPORT_DIR, cost_usd, load_questions
from regqa.retrieve import load_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[2]
JUDGE_PROMPT_VERSION = "1.0"
MANUAL_SAMPLE_SIZE = 20
SEED = 42

JUDGE_SYSTEM_PROMPT = """You check answers written by a question-answering assistant for \
pharmaceutical regulatory guidance. Each answer is a list of statements; each statement cites \
passages from the guidance documents. You get the question, the statements and the full text of \
the cited passages.

Judge each statement only against the passages it cites, not against your own knowledge:
- supported: everything in the statement is stated in, or directly implied by, the cited passages.
- partially_supported: the core is supported, but the statement adds something, is stronger than \
the passage (for example "must" where the passage says "should"), drops a condition or \
generalises beyond it.
- not_supported: the cited passages do not say this, or say something different.
Give a short reason that quotes the relevant words of the passage. Be strict: when in doubt \
between two verdicts, choose the lower one.

If a reference evidence quote is given, also compare the whole answer with it:
- consistent: the answer contains the information in the reference, possibly in other words.
- partially_consistent: the answer contains part of it.
- inconsistent: the answer contradicts it.
- not_addressed: the answer does not contain that information.
If no reference is given, use "no_reference".
"""


class StatementVerdict(BaseModel):
    statement_id: str
    verdict: Literal["supported", "partially_supported", "not_supported"]
    reason: str


class JudgeOutput(BaseModel):
    statements: list[StatementVerdict]
    reference: Literal[
        "consistent", "partially_consistent", "inconsistent", "not_addressed", "no_reference"
    ]
    reference_reason: str


def judge_prompt_sha256() -> str:
    import hashlib

    return hashlib.sha256(JUDGE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


# --- Inputs from the audit log --------------------------------------------------------------------
def latest_run_id(entries: list[dict]) -> str:
    runs = [
        e["context"]["run_id"]
        for e in entries
        if e.get("context", {}).get("source") == "evaluation"
    ]
    if not runs:
        raise ValueError("No evaluation run in the audit log: run `make eval-answers` first")
    return runs[-1]


def answers_to_judge(entries: list[dict], run_id: str, all_repeats: bool = False) -> list[dict]:
    """Answered entries of one evaluation run (repeat 1 only unless all_repeats)."""
    selected = []
    for e in entries:
        ctx = e.get("context", {})
        if ctx.get("run_id") != run_id or e["status"] != "answered":
            continue
        if not all_repeats and ctx.get("repeat") != 1:
            continue
        selected.append(e)
    return selected


def build_judge_prompt(entry: dict, chunk_text: dict[str, str], evidence: str) -> str:
    pid_to_chunk = {r["passage_id"]: r["chunk_id"] for r in entry["retrieved"]}
    statements = entry["answer"]["statements"]
    cited = sorted({c for st in statements for c in st["citations"]}, key=lambda p: int(p[1:]))
    parts = [f"<question>\n{entry['question']}\n</question>", "<passages>"]
    for pid in cited:
        parts.append(f'<passage id="{pid}">\n{chunk_text[pid_to_chunk[pid]]}\n</passage>')
    parts.append("</passages>\n<statements>")
    for i, st in enumerate(statements, start=1):
        cites = ", ".join(st["citations"])
        parts.append(f'<statement id="S{i}" cites="{cites}">{st["text"]}</statement>')
    parts.append("</statements>")
    if evidence:
        parts.append(f"<reference_evidence>\n{evidence}\n</reference_evidence>")
    else:
        parts.append("<reference_evidence>none</reference_evidence>")
    return "\n".join(parts)


# --- Running the judge -------------------------------------------------------------------------------
def judge_entry(entry: dict, chunk_text: dict[str, str], evidence: str, backend) -> dict:
    prompt = build_judge_prompt(entry, chunk_text, evidence)
    try:
        result = backend.generate(JUDGE_SYSTEM_PROMPT, prompt, output_format=JudgeOutput)
    except Exception as exc:
        result = generate.LLMResult(None, "exception", backend.model, backend.name, error=repr(exc))
    return {"entry": entry, "result": result}


def statement_rows(judged: dict, kind: str, outcome: str) -> list[dict]:
    """One row per statement; a statement the judge skipped is marked 'missing'."""
    entry, result = judged["entry"], judged["result"]
    out: JudgeOutput | None = result.answer
    verdicts = {v.statement_id: v for v in out.statements} if out else {}
    rows = []
    for i, st in enumerate(entry["answer"]["statements"], start=1):
        v = verdicts.get(f"S{i}")
        rows.append(
            {
                "qid": entry["context"]["qid"],
                "repeat": entry["context"]["repeat"],
                "kind": kind,
                "outcome": outcome,
                "statement_id": f"S{i}",
                "statement": st["text"],
                "citations": " ".join(st["citations"]),
                "verdict": v.verdict if v else ("error" if out is None else "missing"),
                "reason": v.reason if v else result.error,
                "reference": out.reference if out else "error",
                "reference_reason": out.reference_reason if out else "",
            }
        )
    return rows


def summarise(rows: pd.DataFrame) -> dict:
    per_answer = rows.groupby(["qid", "repeat"])
    all_supported = per_answer["verdict"].apply(lambda s: (s == "supported").all())
    ref = per_answer.first()[["kind", "outcome", "reference"]]
    answerable = ref[ref["kind"] == "answerable"]
    return {
        "n_answers": int(len(ref)),
        "n_statements": int(len(rows)),
        "statement_verdicts": rows["verdict"].value_counts().to_dict(),
        "faithfulness_statements": float((rows["verdict"] == "supported").mean()),
        "answers_all_supported": float(all_supported.mean()),
        "reference_by_outcome": answerable.groupby("outcome")["reference"]
        .value_counts()
        .unstack(fill_value=0)
        .to_dict(orient="index"),
    }


HUMAN_CHECK_NOTE = (
    "Human check (not done yet): the blind manual review sample "
    "(`data/eval/manual_review_faithfulness_p{v}.csv`, 20 random statements, seed 42) is left empty "
    "for now. When it is filled in, `make judge-agreement` counts how often the judge and the human "
    "reviewer give the same verdict and lists where they differ."
)


def summary_markdown(s: dict, meta: dict) -> str:
    v = s["statement_verdicts"]
    lines = [
        f"# Faithfulness judge · run {meta['run_id']} (prompt {meta['answer_prompt_version']})",
        "",
        f"Judge `{meta['judge_model']}` (effort {meta['judge_effort']}), judge prompt "
        f"{meta['judge_prompt_version']}, repeat 1 only, commit `{meta['git_commit']}`. "
        "The judge is the same model that wrote the answers: treat these figures as an upper "
        "bound until the manual review measures agreement.",
        "",
        "| Measure | Result |",
        "|---|---|",
        f"| Answers judged | {s['n_answers']} |",
        f"| Statements judged | {s['n_statements']} |",
        f"| Supported | {v.get('supported', 0)} |",
        f"| Partially supported | {v.get('partially_supported', 0)} |",
        f"| Not supported | {v.get('not_supported', 0)} |",
        f"| Judge errors or skipped statements | {v.get('error', 0) + v.get('missing', 0)} |",
        f"| Statements fully supported | {100 * s['faithfulness_statements']:.0f}% |",
        f"| Answers with every statement supported | {100 * s['answers_all_supported']:.0f}% |",
        "",
        "Answer vs gold evidence, by evaluation outcome (answers):",
        "",
    ]
    for outcome, counts in s["reference_by_outcome"].items():
        detail = ", ".join(f"{k} {n}" for k, n in counts.items() if n)
        lines.append(f"- {outcome}: {detail}")
    lines += ["", HUMAN_CHECK_NOTE.format(v=meta["answer_prompt_version"])]
    return "\n".join(lines) + "\n"


# --- Manual review (written by Simone, blind to the judge) ------------------------------------------
def manual_review_path(prompt_version: str) -> Path:
    return PROJECT_ROOT / "data" / "eval" / f"manual_review_faithfulness_p{prompt_version}.csv"


def write_manual_sample(rows: pd.DataFrame, chunk_texts: dict, path: Path) -> bool:
    """Random sample for Simone, without the judge's verdicts. Never overwrites his work."""
    if path.exists():
        return False
    rng = random.Random(SEED)
    picked = rng.sample(range(len(rows)), min(MANUAL_SAMPLE_SIZE, len(rows)))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["qid", "repeat", "statement_id", "statement", "cited_passages",
                    "simone_verdict", "simone_note"])  # fmt: skip
        for i in sorted(picked):
            r = rows.iloc[i]
            passages = "\n\n".join(chunk_texts[(r["qid"], c)] for c in r["citations"].split())
            w.writerow([r["qid"], r["repeat"], r["statement_id"], r["statement"], passages, "", ""])
    return True


def agreement(judge_rows: pd.DataFrame, manual: pd.DataFrame) -> dict:
    # An all-empty column is read as numbers: force text before comparing.
    manual = manual.assign(
        simone_verdict=manual["simone_verdict"].astype("string").fillna("").str.strip(),
        repeat=manual["repeat"].astype(int),
    )
    done = manual[manual["simone_verdict"] != ""]
    keys = ["qid", "repeat", "statement_id"]
    merged = done.merge(judge_rows[keys + ["verdict"]], on=keys)
    agree = merged["simone_verdict"] == merged["verdict"]
    return {
        "n_reviewed": int(len(merged)),
        "agreement": float(agree.mean()) if len(merged) else float("nan"),
        "confusion": pd.crosstab(merged["simone_verdict"], merged["verdict"]).to_dict(),
        "disagreements": merged.loc[~agree, keys + ["simone_verdict", "verdict"]].to_dict(
            "records"
        ),
    }


# --- CLI ---------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="LLM judge for answer faithfulness.")
    parser.add_argument("--run-id", default=None, help="evaluation run (default: latest)")
    parser.add_argument("--agreement", action="store_true", help="compare with manual review")
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    args = parser.parse_args(argv)

    stem = f"judge_p{generate.PROMPT_VERSION}"
    if args.agreement:
        judge_rows = pd.read_csv(REPORT_DIR / f"{stem}_statements.csv")
        manual = pd.read_csv(manual_review_path(generate.PROMPT_VERSION))
        result = agreement(judge_rows, manual)
        print(json.dumps(result, indent=2, default=str))
        (REPORT_DIR / f"{stem}_agreement.json").write_text(
            json.dumps(result, indent=2, default=str), "utf-8"
        )
        return 0

    entries = audit.read_entries()
    run_id = args.run_id or latest_run_id(entries)
    to_judge = answers_to_judge(entries, run_id)
    runs = pd.read_csv(REPORT_DIR / f"answers_dev_p{generate.PROMPT_VERSION}_runs.csv")
    outcome_of = {(r.qid, r.repeat): (r.kind, r.outcome) for r in runs.itertuples()}
    questions = load_questions().set_index("qid")
    chunks = load_chunks().set_index("chunk_id")["text"].to_dict()

    model = os.getenv("JUDGE_MODEL", "claude-haiku-5-5")
    backend = generate.AnthropicBackend(model=model, effort="high", max_tokens=8000)
    est = cost_usd(model, len(to_judge) * 3000, len(to_judge) * 1500)
    print(f"Run {run_id}: {len(to_judge)} answers to judge with {model}, "
          f"about ${est:.2f} at assumed prices.")  # fmt: skip
    if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
        print("Stopped, nothing sent.")
        return 1

    def work(entry):
        qid = entry["context"]["qid"]
        return judge_entry(entry, chunks, questions.loc[qid, "evidence"], backend)

    with ThreadPoolExecutor(max_workers=4) as pool:
        judged = list(pool.map(work, to_judge))

    rows, in_tok, out_tok = [], 0, 0
    passage_text = {}
    for j in judged:
        e = j["entry"]
        key = (e["context"]["qid"], e["context"]["repeat"])
        kind, outcome = outcome_of.get(key, ("", ""))
        rows += statement_rows(j, kind, outcome)
        in_tok += j["result"].input_tokens
        out_tok += j["result"].output_tokens
        for r in e["retrieved"]:
            passage_text[(e["context"]["qid"], r["passage_id"])] = chunks[r["chunk_id"]]
    rows = pd.DataFrame(rows)
    summary = summarise(rows)
    summary["estimated_cost_usd"] = cost_usd(model, in_tok, out_tok)
    meta = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(),
        "judge_model": model,
        "judge_effort": backend.settings["effort"],
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "judge_prompt_sha256": judge_prompt_sha256(),
        "answer_prompt_version": generate.PROMPT_VERSION,
    }
    rows.to_csv(REPORT_DIR / f"{stem}_statements.csv", index=False)
    (REPORT_DIR / f"{stem}.json").write_text(
        json.dumps({"metadata": meta, "summary": summary}, indent=2, default=str), "utf-8"
    )
    md = summary_markdown(summary, meta)
    (REPORT_DIR / f"{stem}.md").write_text(md, "utf-8")
    print("\n" + md)
    from regqa import report_figures  # figure embedded in the judge report

    report_figures.judge_figures()

    sample_path = manual_review_path(generate.PROMPT_VERSION)
    if write_manual_sample(rows, passage_text, sample_path):
        print(f"Manual review sample ({MANUAL_SAMPLE_SIZE} statements, no judge verdicts) -> "
              f"{sample_path.relative_to(PROJECT_ROOT)}")  # fmt: skip
    else:
        print(f"Manual review file already exists, not overwritten: {sample_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
