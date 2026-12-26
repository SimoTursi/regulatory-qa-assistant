"""487 generated questions that measure the search, split into development and test.

An LLM wrote each question from one passage (regqa.measure.question_generator), so the right passage is known.
- development: looked at while improving the system;
- test: used once, at the end.

The two questions written from the same passage are always in the same group. The split is written
once (data/eval/generated_split.csv) and never redrawn: redrawing until the test looks good would
be cheating.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from regqa.answer.retrieve import load_chunks
from regqa.common import PROJECT_ROOT
from regqa.measure import question_generator

SPLIT_PATH = PROJECT_ROOT / "data" / "eval" / "generated_split.csv"
SEED = 42
DEV_SHARE = 0.4


def make_split(
    questions: pd.DataFrame, dev_share: float = DEV_SHARE, seed: int = SEED
) -> pd.DataFrame:
    """Assign whole chunks to dev or test, with the same share in every topic."""
    rng = np.random.default_rng(seed)
    dev: set[str] = set()
    for _, group in questions.groupby("label", sort=True):
        ids = np.array(sorted(group["chunk_id"].unique()))
        dev.update(rng.permutation(ids)[: round(len(ids) * dev_share)])
    out = questions[["qid", "label", "doc_id", "chunk_id"]].copy()
    out["split"] = np.where(out["chunk_id"].isin(dev), "dev", "test")
    return out


def load_generated(split: str, chunks: pd.DataFrame, path: Path = SPLIT_PATH) -> pd.DataFrame:
    """Questions of one group in the gold-set format, so regqa.measure.evaluate works unchanged.

    The evidence is the full text of the source chunk: only that chunk contains it.
    """
    if split not in ("dev", "test"):
        raise ValueError("split must be 'dev' or 'test'")
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found: run `python -m regqa.measure.eval_questions`"
        )
    ids = pd.read_csv(path, dtype=str)
    ids = ids[ids["split"] == split]
    raw = pd.read_csv(question_generator.GENERATED, dtype=str, keep_default_na=False)
    data = ids.merge(raw[["qid", "question"]], on="qid", how="left", validate="one_to_one")
    data = data.merge(chunks[["chunk_id", "text"]], on="chunk_id", how="left")
    if data[["question", "text"]].isna().any().any():
        raise ValueError("The split does not match the questions or chunks: were they rebuilt?")
    return data.rename(columns={"label": "topic", "text": "evidence"})[
        ["qid", "topic", "doc_id", "question", "evidence"]
    ]


def main(path: Path = SPLIT_PATH) -> int:
    if path.exists():
        print(f"{path.name} already exists and is never redrawn. Nothing done.")
        return 0
    split = make_split(question_generator.usable_questions())
    missing = set(split["chunk_id"]) - set(load_chunks()["chunk_id"])
    if missing:
        print(f"{len(missing)} source chunks no longer exist: were the chunks rebuilt?")
        return 1
    split.to_csv(path, index=False)
    print(f"Saved {path.name}")
    print(pd.crosstab(split["label"], split["split"], margins=True).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
