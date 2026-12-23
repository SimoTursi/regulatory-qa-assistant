"""Tests for the faithfulness judge, with a fake model: no API calls."""

import pandas as pd
import pytest

from regqa import judge
from regqa.generate import LLMResult
from regqa.judge import JudgeOutput, StatementVerdict


def entry(qid="gcp-03", repeat=1, status="answered", run_id="r1"):
    return {
        "context": {"source": "evaluation", "run_id": run_id, "qid": qid, "repeat": repeat},
        "status": status,
        "question": "Who keeps essential records?",
        "retrieved": [
            {"passage_id": "P1", "chunk_id": "e6::1"},
            {"passage_id": "P2", "chunk_id": "e6::2"},
            {"passage_id": "P3", "chunk_id": "e6::3"},
        ],
        "answer": {
            "status": "answered",
            "statements": [
                {"text": "The investigator retains the records.", "citations": ["P1"]},
                {"text": "The sponsor retains them too.", "citations": ["P3", "P1"]},
            ],
            "gaps": [],
        },
    }


CHUNKS = {"e6::1": "Investigator retains records.", "e6::2": "Unused.", "e6::3": "Sponsor retains."}


class FakeJudge:
    name, model, settings = "fake", "claude-haiku-5-5", {"effort": "high"}

    def __init__(self, output=None):
        self.output, self.last_prompt, self.last_format = output, "", None

    def generate(self, system, user, output_format=None):
        self.last_prompt, self.last_format = user, output_format
        return LLMResult(self.output, "end_turn", self.model, self.name, 2000, 500)


def verdicts(*pairs, reference="consistent"):
    return JudgeOutput(
        statements=[StatementVerdict(statement_id=s, verdict=v, reason="r") for s, v in pairs],
        reference=reference,
        reference_reason="rr",
    )


# --- Selecting what to judge ---------------------------------------------------------------------
def test_latest_run_id_and_selection():
    entries = [entry(run_id="old"), entry(run_id="new"), entry(run_id="new", repeat=2),
               entry(run_id="new", qid="oos-01", status="not_covered"),
               {"context": {"source": "cli"}, "status": "answered"}]  # fmt: skip
    assert judge.latest_run_id(entries) == "new"
    picked = judge.answers_to_judge(entries, "new")
    assert [(e["context"]["qid"], e["context"]["repeat"]) for e in picked] == [("gcp-03", 1)]
    assert len(judge.answers_to_judge(entries, "new", all_repeats=True)) == 2


def test_no_evaluation_run_is_a_clear_error():
    with pytest.raises(ValueError, match="make eval-answers"):
        judge.latest_run_id([{"context": {"source": "cli"}}])


# --- Prompt ---------------------------------------------------------------------------------------
def test_judge_prompt_has_only_cited_passages_statements_and_reference():
    prompt = judge.build_judge_prompt(entry(), CHUNKS, "Essential records should be retained")
    assert '<passage id="P1">\nInvestigator retains records.' in prompt
    assert '<passage id="P3">' in prompt and "Unused." not in prompt  # P2 is not cited
    assert '<statement id="S2" cites="P3, P1">The sponsor retains them too.</statement>' in prompt
    assert "<reference_evidence>\nEssential records should be retained" in prompt


def test_judge_prompt_without_reference_for_unanswerable_questions():
    assert "<reference_evidence>none</reference_evidence>" in judge.build_judge_prompt(
        entry(), CHUNKS, ""
    )


def test_judge_system_prompt_is_strict_and_passage_bound():
    sp = judge.JUDGE_SYSTEM_PROMPT
    assert "only against the passages it cites" in sp and "choose the lower one" in sp


# --- Turning verdicts into rows -------------------------------------------------------------------------
def test_judge_entry_uses_the_judge_schema():
    fake = FakeJudge(verdicts(("S1", "supported"), ("S2", "supported")))
    judge.judge_entry(entry(), CHUNKS, "ev", fake)
    assert fake.last_format is JudgeOutput


def test_statement_rows_mark_skipped_statements():
    judged = judge.judge_entry(entry(), CHUNKS, "ev", FakeJudge(verdicts(("S1", "supported"))))
    rows = judge.statement_rows(judged, "answerable", "answered_cites_gold")
    assert [r["verdict"] for r in rows] == ["supported", "missing"]


def test_statement_rows_on_judge_failure():
    judged = judge.judge_entry(entry(), CHUNKS, "ev", FakeJudge(None))
    assert {r["verdict"] for r in judge.statement_rows(judged, "answerable", "x")} == {"error"}


def test_summary_counts_statements_and_answers():
    j1 = judge.judge_entry(
        entry("a"), CHUNKS, "ev", FakeJudge(verdicts(("S1", "supported"), ("S2", "supported")))
    )
    j2 = judge.judge_entry(entry("b"), CHUNKS, "ev",
                           FakeJudge(verdicts(("S1", "supported"), ("S2", "partially_supported"),
                                              reference="not_addressed")))  # fmt: skip
    rows = pd.DataFrame(judge.statement_rows(j1, "answerable", "answered_cites_gold")
                        + judge.statement_rows(j2, "answerable", "answered_other_passages"))  # fmt: skip
    s = judge.summarise(rows)
    assert s["n_answers"] == 2 and s["n_statements"] == 4
    assert s["faithfulness_statements"] == 0.75
    assert s["answers_all_supported"] == 0.5
    assert s["reference_by_outcome"]["answered_other_passages"]["not_addressed"] == 1
    md = judge.summary_markdown(s, {"run_id": "r1", "answer_prompt_version": "1.1",
                                    "judge_model": "m", "judge_effort": "high",
                                    "judge_prompt_version": "1.0", "git_commit": "abc"})  # fmt: skip
    assert "| Partially supported | 1 |" in md
    assert "manual_review_faithfulness_p1.1.csv" in md and "make judge-agreement" in md


# --- Manual review ------------------------------------------------------------------------------------------
def judged_rows():
    j = judge.judge_entry(
        entry(), CHUNKS, "ev", FakeJudge(verdicts(("S1", "supported"), ("S2", "not_supported")))
    )
    return pd.DataFrame(judge.statement_rows(j, "answerable", "answered_cites_gold"))


def test_manual_sample_hides_the_judge_and_never_overwrites(tmp_path):
    path = tmp_path / "manual.csv"
    texts = {
        ("gcp-03", "P1"): "Investigator retains records.",
        ("gcp-03", "P3"): "Sponsor retains.",
    }
    assert judge.write_manual_sample(judged_rows(), texts, path)
    sample = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert "verdict" not in sample.columns and "reason" not in sample.columns
    assert set(sample["simone_verdict"]) == {""}
    path.write_text(path.read_text() + "edited by Simone\n")
    assert not judge.write_manual_sample(judged_rows(), texts, path)
    assert path.read_text().endswith("edited by Simone\n")


def test_agreement_ignores_rows_not_yet_reviewed():
    manual = pd.DataFrame({"qid": ["gcp-03"], "repeat": ["1"], "statement_id": ["S1"],
                           "simone_verdict": [float("nan")]})  # fmt: skip
    assert judge.agreement(judged_rows(), manual)["n_reviewed"] == 0


def test_agreement_with_manual_review():
    manual = pd.DataFrame({"qid": ["gcp-03", "gcp-03"], "repeat": [1, 1], "statement_id": ["S1", "S2"],
                           "simone_verdict": ["supported", "partially_supported"]})  # fmt: skip
    result = judge.agreement(judged_rows(), manual)
    assert result["n_reviewed"] == 2 and result["agreement"] == 0.5
    assert result["disagreements"][0]["statement_id"] == "S2"
