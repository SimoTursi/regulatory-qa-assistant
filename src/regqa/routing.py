"""The question router in the live flow (step 5d): between the question and the retrieval.

    python -m regqa.routing evaluate      # retrieval with vs without the router, gold dev set

What it does for each question:
1. the embeddings router (chosen in step 5c) predicts a topic and how sure it is;
2. if it is sure (confidence >= THRESHOLD) and the topic is a document group, retrieval looks only
   at that group's documents; otherwise it searches the whole corpus, exactly as before;
3. "out_of_scope" never blocks anything: if the router is sure, the user sees a warning, and the
   language model still decides (it already declines 97% of unanswerable dev questions).

How the filter works: the retriever scores every chunk as usual, then chunks outside the allowed
documents get a score of minus infinity, so they can never be in the top k. BM25, embeddings and
the hybrid retriever all work unchanged.

THRESHOLD is fixed BEFORE measuring the effect on retrieval, from the router's own cross-validation
(reports/router/router_embeddings_logreg_predictions.csv): at confidence >= 0.6 the router was
right on 93% of questions from documents it had never seen (25% of questions). A wrong filter
hides the right passage, so precision matters more than coverage. The report also shows other
thresholds, as a sensitivity check, not to pick the best one on the evaluation questions.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from regqa import router_data
from regqa.retrieve import top_k

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROUTER_MODEL = PROJECT_ROOT / "models" / "router_embeddings_logreg.joblib"
REPORT_DIR = PROJECT_ROOT / "reports" / "router"
THRESHOLD = 0.6
SENSITIVITY = (0.4, 0.5, 0.6, 0.7, 0.8)
OUT_OF_SCOPE = router_data.OUT_OF_SCOPE_LABEL


@dataclass
class RouteDecision:
    label: str
    confidence: float
    threshold: float
    filtered: bool  # retrieval limited to the topic's documents
    allowed_doc_ids: list[str] = field(default_factory=list)
    out_of_scope_warning: bool = False
    model: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["confidence"] = round(self.confidence, 3)
        return d

    def message(self) -> str:
        """One line for the user."""
        if self.out_of_scope_warning:
            return (
                f"Router: this question looks outside the covered topics (confidence "
                f"{self.confidence:.2f}). Searching all documents anyway."
            )
        if self.filtered:
            return (
                f"Router: topic {self.label} (confidence {self.confidence:.2f}) -> search limited "
                f"to its {len(self.allowed_doc_ids)} documents."
            )
        return (
            f"Router: best guess {self.label}, confidence {self.confidence:.2f} below "
            f"{self.threshold} -> searching all documents."
        )


class QuestionRouter:
    """Wraps the trained classifier: question -> RouteDecision.

    `encode_question` turns a question into the embedding the classifier was trained on (bge-small,
    no query instruction). It is passed in so the embedding model is loaded once and shared with
    retrieval, and so tests can use a fake.
    """

    def __init__(
        self,
        classifier,
        encode_question: Callable[[str], np.ndarray],
        topic_docs: dict[str, list[str]],
        threshold: float = THRESHOLD,
        model_name: str = "embeddings+logreg",
    ):
        self.classifier = classifier
        self.encode_question = encode_question
        self.topic_docs = topic_docs
        self.threshold = threshold
        self.model_name = model_name

    def probabilities(self, question: str) -> dict[str, float]:
        vec = np.asarray(self.encode_question(question), dtype=np.float32).reshape(1, -1)
        proba = self.classifier.predict_proba(vec)[0]
        return dict(zip(self.classifier.classes_, proba.round(4).tolist(), strict=True))

    def decide(self, question: str, threshold: float | None = None) -> RouteDecision:
        threshold = self.threshold if threshold is None else threshold
        probs = self.probabilities(question)
        label = max(probs, key=probs.get)
        confidence = float(probs[label])
        sure = confidence >= threshold
        docs = self.topic_docs.get(label, [])
        return RouteDecision(
            label=label,
            confidence=confidence,
            threshold=threshold,
            filtered=sure and label != OUT_OF_SCOPE and bool(docs),
            allowed_doc_ids=docs if sure and label != OUT_OF_SCOPE else [],
            out_of_scope_warning=sure and label == OUT_OF_SCOPE,
            model=self.model_name,
        )


def topic_documents(chunks: pd.DataFrame) -> dict[str, list[str]]:
    """Topic -> documents in that group, from the chunk table (topic comes from sources.csv)."""
    return {t: sorted(g["doc_id"].unique()) for t, g in chunks.groupby("topic")}


class RoutedRetriever:
    """Any retriever with `scores(query)` and `chunks`, plus the router in front of it."""

    def __init__(self, base, router: QuestionRouter):
        self.base = base
        self.router = router
        self.chunks = base.chunks
        self.last_decision: RouteDecision | None = None

    @property
    def name(self) -> str:
        return f"{self.base.name} + router({self.router.model_name}, threshold={self.router.threshold})"

    def search_with(self, query: str, decision: RouteDecision, k: int = 5) -> pd.DataFrame:
        scores = np.asarray(self.base.scores(query), dtype=float)
        if decision.filtered:
            allowed = self.chunks["doc_id"].isin(decision.allowed_doc_ids).to_numpy()
            scores = np.where(allowed, scores, -np.inf)
        result = top_k(self.chunks, scores, k)
        return result[np.isfinite(result["score"])]

    def search(self, query: str, k: int = 5) -> pd.DataFrame:
        decision = self.router.decide(query)
        self.last_decision = decision
        return self.search_with(query, decision, k)


def build_routed_retriever(threshold: float = THRESHOLD, model_path: Path = ROUTER_MODEL):
    """Hybrid retriever + embeddings router, sharing one copy of the embedding model in memory."""
    import joblib

    from regqa import embed
    from regqa.retrieve import BM25Retriever, EmbeddingRetriever, HybridRetriever, load_chunks

    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found: run `make router-eval` first.")
    chunks = load_chunks()
    model_name = embed.model_name_from_env()
    model = embed.load_model(model_name)
    emb = EmbeddingRetriever.from_cache(chunks, model_name, model=model)
    hybrid = HybridRetriever([BM25Retriever(chunks), emb])

    def encode_question(question: str) -> np.ndarray:
        return embed.encode(model, [question])[0]  # no query instruction, as in training

    router = QuestionRouter(
        joblib.load(model_path), encode_question, topic_documents(chunks), threshold,
        model_name=f"embeddings({embed.model_slug(model_name)})+logreg",
    )  # fmt: skip
    return RoutedRetriever(hybrid, router)


# --- Evaluation: retrieval with vs without the router -----------------------------------------------
def first_relevant_rank(passages: pd.DataFrame, doc_id: str, evidence: str) -> int | None:
    from regqa.evaluate import is_relevant

    for row in passages.itertuples():
        if is_relevant(row.doc_id, row.text, doc_id, evidence):
            return int(row.rank)
    return None


def routing_table(routed: RoutedRetriever, gold: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """One row per gold question: router decision at every threshold, rank with and without it."""
    rows = []
    for q in gold.itertuples():
        probs = routed.router.probabilities(q.question)
        label = max(probs, key=probs.get)
        base = routed.search_with(q.question, RouteDecision(label, 0, 1, False), k)
        row = {
            "qid": q.qid,
            "topic": q.topic,
            "predicted": label,
            "confidence": round(float(probs[label]), 3),
            "rank_without": first_relevant_rank(base, q.doc_id, q.evidence),
        }
        for t in SENSITIVITY:
            decision = routed.router.decide(q.question, threshold=t)
            ranked = routed.search_with(q.question, decision, k) if decision.filtered else base
            row[f"filtered@{t}"] = decision.filtered
            row[f"rank@{t}"] = first_relevant_rank(ranked, q.doc_id, q.evidence)
        rows.append(row)
    return pd.DataFrame(rows)


def hits(ranks: pd.Series, k: int) -> int:
    return int((ranks.notna() & (ranks <= k)).sum())


def mrr(ranks: pd.Series) -> float:
    return round(float((1 / ranks.dropna()).sum() / len(ranks)), 3)


def summarise_routing(table: pd.DataFrame, threshold: float = THRESHOLD) -> dict:
    def stats(ranks: pd.Series) -> dict:
        return {"hit@1": hits(ranks, 1), "hit@5": hits(ranks, 5), "hit@10": hits(ranks, 10),
                "mrr@10": mrr(ranks)}  # fmt: skip

    out = {"n_questions": int(len(table)), "threshold": threshold,
           "without_router": stats(table["rank_without"])}  # fmt: skip
    for t in SENSITIVITY:
        f = table[f"filtered@{t}"]
        right = f & (table["predicted"] == table["topic"])
        before, after = table["rank_without"], table[f"rank@{t}"]
        b, a = before.fillna(99), after.fillna(99)
        out[f"threshold_{t}"] = {
            **stats(after),
            "filtered": int(f.sum()),
            "filtered_right_topic": int(right.sum()),
            "filtered_wrong_topic": int((f & ~right).sum()),
            "rank_better": int((a < b).sum()),
            "rank_worse": int((a > b).sum()),
            "lost_from_top5": int(((b <= 5) & (a > 5)).sum()),
            "gained_into_top5": int(((b > 5) & (a <= 5)).sum()),
        }
    return out


def out_of_scope_check(router: QuestionRouter, questions: pd.DataFrame) -> pd.DataFrame:
    """Router decision on the unanswerable dev questions (warning, never a block)."""
    rows = []
    for q in questions.itertuples():
        d = router.decide(q.question)
        rows.append({"qid": q.qid, "category": q.category, "predicted": d.label,
                     "confidence": round(d.confidence, 3), "warning": d.out_of_scope_warning,
                     "filtered": d.filtered})  # fmt: skip
    return pd.DataFrame(rows)


def report_markdown(s: dict, table: pd.DataFrame, oos: pd.DataFrame, meta: dict,
                    figures: list[str]) -> str:  # fmt: skip
    chosen = s[f"threshold_{THRESHOLD}"]
    w = s["without_router"]
    n = s["n_questions"]
    lines = [
        "# Router in the live flow: retrieval with vs without it (step 5d)",
        "",
        f"Gold dev set ({n} questions, never used to train the router) · hybrid retriever · "
        f"embeddings router, threshold {THRESHOLD} fixed before this run · commit "
        f"`{meta['git_commit']}`.",
        "",
        *[f"{f}\n" for f in figures],
        f"| Right passage found | Without router | With router (threshold {THRESHOLD}) |",
        "|---|---|---|",
        f"| In 1st place | {w['hit@1']} of {n} | {chosen['hit@1']} of {n} |",
        f"| In the top 5 (what the model sees) | {w['hit@5']} of {n} | {chosen['hit@5']} of {n} |",
        f"| In the top 10 | {w['hit@10']} of {n} | {chosen['hit@10']} of {n} |",
        f"| MRR@10 | {w['mrr@10']} | {chosen['mrr@10']} |",
        "",
        f"The router filtered {chosen['filtered']} of {n} questions: {chosen['filtered_right_topic']}"
        f" to the right topic, {chosen['filtered_wrong_topic']} to a wrong one (the right passage "
        f"is then hidden). The right passage moved up for {chosen['rank_better']} questions and down "
        f"for {chosen['rank_worse']}; {chosen['gained_into_top5']} entered the top 5 and "
        f"{chosen['lost_from_top5']} left it.",
        "",
        "## Sensitivity to the threshold (shown for transparency, not used to choose)",
        "",
        "| Threshold | Questions filtered | Wrong topic | In top 5 | In top 10 | MRR@10 |",
        "|---|---|---|---|---|---|",
        f"| no router | 0 | 0 | {w['hit@5']} | {w['hit@10']} | {w['mrr@10']} |",
    ]
    for t in SENSITIVITY:
        v = s[f"threshold_{t}"]
        lines.append(f"| {t} | {v['filtered']} | {v['filtered_wrong_topic']} | {v['hit@5']} | "
                     f"{v['hit@10']} | {v['mrr@10']} |")  # fmt: skip
    warned = oos[oos["warning"]]
    lines += [
        "",
        "## Out-of-scope warnings on the unanswerable dev questions",
        "",
        f"Warnings: {len(warned)} of {len(oos)} ("
        + (", ".join(f"{r.qid} [{r.category}]" for r in warned.itertuples()) or "none")
        + "). A warning never blocks: the language model still decides.",
        "",
        "## Per question (threshold " + str(THRESHOLD) + ")",
        "",
        "| qid | true topic | router | confidence | filtered | rank without | rank with |",
        "|---|---|---|---|---|---|---|",
    ]

    def fmt(x) -> str:
        return "-" if pd.isna(x) else str(int(x))

    for _, r in table.iterrows():
        lines.append(
            f"| {r['qid']} | {r['topic']} | {r['predicted']} | {r['confidence']:.2f} | "
            f"{'yes' if r[f'filtered@{THRESHOLD}'] else 'no'} | {fmt(r['rank_without'])} | "
            f"{fmt(r[f'rank@{THRESHOLD}'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from regqa.evaluate import GOLD_DEV, git_commit, load_gold
    from regqa.evaluate_answers import UNANSWERABLE_DEV

    parser = argparse.ArgumentParser(description="Router in the live flow.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("evaluate", help="retrieval with vs without the router (gold dev, no API)")
    parser.parse_args(argv)

    routed = build_routed_retriever()
    table = routing_table(routed, load_gold(GOLD_DEV))
    summary = summarise_routing(table)
    oos = out_of_scope_check(routed.router, pd.read_csv(UNANSWERABLE_DEV))
    meta = {"git_commit": git_commit(), "router": routed.name, "threshold": THRESHOLD}

    from regqa import plots, router_plots

    figs = router_plots.make_routing_figures(summary)
    images = [plots.md_image(f, REPORT_DIR, "router effect on retrieval") for f in figs]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "routing_retrieval.json").write_text(
        json.dumps({"metadata": meta, "summary": summary, "out_of_scope": oos.to_dict("records")},
                   indent=2, default=str), "utf-8")  # fmt: skip
    table.to_csv(REPORT_DIR / "routing_retrieval_per_question.csv", index=False)
    md = report_markdown(summary, table, oos, meta, images)
    (REPORT_DIR / "routing_retrieval.md").write_text(md, "utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
