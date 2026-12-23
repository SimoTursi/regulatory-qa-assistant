"""Tests for the report figures of steps 3-4: drawn from saved files, embedded idempotently."""

import json

import pandas as pd

from regqa import report_figures as rf


def test_embed_inserts_after_first_paragraph_and_replaces_on_rerun(tmp_path):
    md = tmp_path / "r.md"
    md.write_text("# Title\n\nFirst paragraph\nstill first.\n\n## Results\n\n| a |\n")
    rf.embed(md, ["![one](figures/one.png)"])
    text = md.read_text()
    assert text.index("figures/one.png") < text.index("## Results")
    assert text.index("still first.") < text.index(rf.START)
    rf.embed(md, ["![two](figures/two.png)"])
    text = md.read_text()
    assert text.count(rf.START) == 1 and "one.png" not in text and "two.png" in text


def test_embed_skips_missing_reports(tmp_path):
    assert rf.embed(tmp_path / "missing.md", ["x"]) is False


def test_rank_buckets_count_every_question():
    per_q = pd.DataFrame({"first_relevant_rank": [1, 2, 3, 5, 7, None]})
    b = rf.rank_buckets(per_q)
    assert b.to_dict() == {"1st": 1, "2nd-3rd": 2, "4th-5th": 1, "6th-10th": 1, "not in top 10": 1}


def test_retrieval_figures_from_saved_files(tmp_path, monkeypatch):
    monkeypatch.setattr(rf, "RETRIEVAL", tmp_path)
    metrics = {f"hit@{k}": v for k, v in zip(rf.KS, (0.4, 0.7, 0.8, 0.9), strict=True)}
    for name in rf.RETRIEVERS:
        (tmp_path / f"{name}_gold_dev.json").write_text(
            json.dumps({"metrics": {**metrics, "n_questions": 4}})
        )
        pd.DataFrame({"first_relevant_rank": [1, 3, None, 6]}).to_csv(
            tmp_path / f"{name}_gold_dev_per_question.csv", index=False
        )
    (tmp_path / "retrieval_comparison.md").write_text("# Retrieval\n\nDecision.\n")
    paths = rf.retrieval_figures()
    assert len(paths) == 2 and all(p.stat().st_size > 10_000 for p in paths)
    assert "figures/retrieval_hit_at_k.png" in (tmp_path / "retrieval_comparison.md").read_text()


def summary(invalid: int, cites: int) -> dict:
    return {
        "n_questions_answerable": 2,
        "n_questions_unanswerable": 1,
        "answerable": {"outcomes": {"answered_cites_gold": cites, "invalid": invalid}},
        "unanswerable": {"correct_refusal": 1.0},
        "validation": {"invalid_runs": invalid},
        "consistency": {"same_status_all_repeats": 2 / 3},
        "baseline_no_retrieval": {"unanswerable_correct_refusal": 0.0, "verifiable_citations": 0},
    }


def test_answer_and_judge_figures_use_the_latest_full_run(tmp_path, monkeypatch):
    monkeypatch.setattr(rf, "ANSWERS", tmp_path)
    for ver, s in (("1.0", summary(2, 3)), ("1.1", summary(0, 5)), ("1.1_smoke", summary(9, 9))):
        (tmp_path / f"answers_dev_p{ver}.json").write_text(json.dumps({"summary": s}))
    (tmp_path / "answers_dev_p1.1.md").write_text("# Answers\n\nMeta line.\n")
    paths = rf.answers_figures()
    assert [p.name for p in paths] == [
        "answers_outcomes_p1.1.png", "answers_rag_vs_no_rag_p1.1.png",
        "answers_prompt_versions.png",
    ]  # fmt: skip
    judge = {"n_answers": 2, "n_statements": 5, "answers_all_supported": 0.5,
             "statement_verdicts": {"supported": 4, "partially_supported": 1}}  # fmt: skip
    (tmp_path / "judge_p1.1.json").write_text(json.dumps({"summary": judge}))
    (tmp_path / "judge_p1.1.md").write_text("# Judge\n\nMeta.\n")
    assert rf.judge_figures()[0].name == "judge_verdicts_p1.1.png"
    assert "figures/judge_verdicts_p1.1.png" in (tmp_path / "judge_p1.1.md").read_text()
