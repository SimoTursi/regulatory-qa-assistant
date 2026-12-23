"""Question router (step 5): predict the topic of a question, or out_of_scope.

5b: baseline TF-IDF + logistic regression. 5c: embeddings (bge-small, the model already used for
retrieval) + logistic regression, on exactly the same folds, then a side-by-side comparison.
5c (combination): the average of the two routers' probabilities, with each router's settings as
already chosen and fixed 50/50 weights (no new grid), and a decision rule written before the run.

    python -m regqa.router evaluate --model all     # or: tfidf, embeddings

How it is evaluated (no leakage, see CLAUDE.md):
- Grouped cross-validation: the group is the source document (out-of-scope: the category), so
  questions written from the same document are never in training and test at the same time. The
  router is always scored on documents it has never seen, as with a new user's question.
- StratifiedGroupKFold with 4 folds keeps the label mix similar across folds (each topic has
  4 documents, so roughly one document per topic is held out in each fold).
- Every question gets exactly one out-of-fold prediction; metrics are computed on all of them.
- A small grid of settings is compared on the same folds and the best by macro-F1 is kept. Picking
  on the same folds flatters the winner a little: stated in the report. The real test comes later,
  on questions written by Simone (step 7), used once.
- External check: the 43 gold dev questions (written in a different way, from the retrieval
  evaluation) plus the 4 out-of-scope questions of unanswerable_dev, scored by a model trained on
  the whole router set. They were never used to build or tune the router.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from regqa import router_data
from regqa.evaluate import GOLD_DEV, git_commit, sha256_of
from regqa.evaluate_answers import UNANSWERABLE_DEV

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "reports" / "router"
MODEL_DIR = PROJECT_ROOT / "models"
SEED = 42
N_FOLDS = 4
LABELS = (*router_data.TOPICS, router_data.OUT_OF_SCOPE_LABEL)

# Small grid: word pairs or not, and how strongly the weights are held back (C: lower = simpler).
TFIDF_GRID = [{"ngram_range": ng, "C": c} for ng in ((1, 1), (1, 2)) for c in (0.5, 2.0, 8.0)]
# Embedding features are dense and few (384): useful values of C are larger than for TF-IDF.
EMBED_GRID = [{"C": c} for c in (0.5, 2.0, 8.0, 32.0)]
EMBED_CACHE = PROJECT_ROOT / "data" / "processed"


# --- Models ------------------------------------------------------------------------------------
def make_tfidf(ngram_range=(1, 2), C=2.0) -> Pipeline:
    """TF-IDF features + logistic regression.

    - sublinear_tf: a word repeated 5 times does not count 5 times as much;
    - stop_words: "the", "what", "should" carry no topic;
    - class_weight="balanced": out_of_scope has 60 questions vs about 100 per topic, so its
      errors are weighted up instead of the model learning to ignore the smaller class.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True, sublinear_tf=True, stop_words="english", ngram_range=ngram_range
                ),
            ),
            (
                "logreg",
                LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=SEED),
            ),
        ]
    )


def make_embedding_logreg(C=8.0) -> LogisticRegression:
    """Logistic regression on precomputed sentence embeddings (384 numbers per question).

    The vectors already have length 1, so no scaling step is needed. Same class weighting as the
    TF-IDF model, so the comparison changes only the features.
    """
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=SEED)


def embed_questions(texts: list[str], model_name: str | None = None, cache_dir: Path = EMBED_CACHE):
    """Sentence embeddings of the questions, cached on disk by a hash of the texts and model.

    No query instruction: BGE's "Represent this sentence for searching relevant passages: " is
    meant for retrieval (question -> passage); here the task is classifying the question itself,
    for which the model card says to embed the text as it is.
    """
    import hashlib

    from regqa import embed

    model_name = model_name or embed.model_name_from_env()
    key = hashlib.sha256(("\n".join([model_name, *texts])).encode("utf-8")).hexdigest()[:16]
    path = cache_dir / f"router_embeddings_{embed.model_slug(model_name)}_{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = embed.encode(embed.load_model(model_name), texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def make_majority() -> DummyClassifier:
    """Always predicts the most frequent label: the floor any real model must beat."""
    return DummyClassifier(strategy="most_frequent")


class Pair:
    """Texts and embedding vectors of the same questions, selectable together by position."""

    def __init__(self, texts: pd.Series, vectors: np.ndarray):
        if len(texts) != len(vectors):
            raise ValueError("texts and vectors must have the same length")
        self.texts, self.vectors = texts.reset_index(drop=True), vectors

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, positions) -> Pair:
        return Pair(self.texts.iloc[positions], self.vectors[positions])


class ProbabilityAverage:
    """Combined router: average of the TF-IDF and embeddings routers' probabilities.

    Each component keeps the settings chosen in 5b/5c; the weight is fixed at 0.5, not tuned. Note:
    the TF-IDF model gives flatter probabilities (C=0.5), so in a plain average the embeddings
    model tends to weigh more. Stated in the report rather than corrected with an extra tuned knob.
    """

    def __init__(self, tfidf_settings: dict, embed_settings: dict, weight: float = 0.5):
        self.tfidf_settings, self.embed_settings, self.weight = (
            tfidf_settings,
            embed_settings,
            weight,
        )

    def fit(self, X: Pair, y):
        self.tfidf_ = make_tfidf(**self.tfidf_settings).fit(X.texts, y)
        self.embed_ = make_embedding_logreg(**self.embed_settings).fit(X.vectors, y)
        if list(self.tfidf_.classes_) != list(self.embed_.classes_):
            raise ValueError("the two routers must know the same labels")
        self.classes_ = self.embed_.classes_
        return self

    def predict_proba(self, X: Pair) -> np.ndarray:
        w = self.weight
        return w * self.tfidf_.predict_proba(X.texts) + (1 - w) * self.embed_.predict_proba(
            X.vectors
        )

    def predict(self, X: Pair) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# --- Cross-validation --------------------------------------------------------------------------
def folds(y: pd.Series, groups: pd.Series, n_folds: int = N_FOLDS, seed: int = SEED) -> list:
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def check_no_group_leak(splits: list, groups: pd.Series) -> None:
    g = np.asarray(groups)
    for train, test in splits:
        shared = set(g[train]) & set(g[test])
        if shared:
            raise AssertionError(f"documents in both train and test: {sorted(shared)}")


def rows(X, positions):
    """Select rows by position from texts (pandas), a feature matrix (numpy) or a Pair."""
    return X.iloc[positions] if hasattr(X, "iloc") else X[positions]


def out_of_fold(make_model, X, y: pd.Series, splits: list) -> pd.DataFrame:
    """One prediction per question, each from a model that never saw that question's document."""
    pred = pd.Series(index=y.index, dtype=object)
    proba = pd.Series(index=y.index, dtype=float)
    fold_of = pd.Series(index=y.index, dtype=int)
    for k, (train, test) in enumerate(splits):
        model = make_model()
        model.fit(rows(X, train), y.iloc[train])
        idx = y.index[test]
        pred.loc[idx] = model.predict(rows(X, test))
        if hasattr(model, "predict_proba"):
            proba.loc[idx] = model.predict_proba(rows(X, test)).max(axis=1)
        fold_of.loc[idx] = k
    return pd.DataFrame({"predicted": pred, "confidence": proba, "fold": fold_of})


def scores(y_true, y_pred) -> dict:
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=LABELS)), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
    }


def per_class(y_true, y_pred) -> dict:
    rep = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    return {
        lab: {k: round(float(rep[lab][k]), 3) for k in ("precision", "recall", "f1-score")}
        | {"n": int(rep[lab]["support"])}
        for lab in LABELS
    }


def confusion(y_true, y_pred) -> pd.DataFrame:
    m = confusion_matrix(y_true, y_pred, labels=LABELS)
    return pd.DataFrame(m, index=LABELS, columns=LABELS)


def top_words(model: Pipeline, n: int = 8) -> dict[str, list[str]]:
    """Words with the largest positive weight per label: what the model actually relies on."""
    vocab = np.array(model.named_steps["tfidf"].get_feature_names_out())
    logreg = model.named_steps["logreg"]
    return {
        lab: vocab[np.argsort(coef)[::-1][:n]].tolist()
        for lab, coef in zip(logreg.classes_, logreg.coef_, strict=True)
    }


def compare_predictions(y: pd.Series, a: pd.Series, b: pd.Series) -> dict:
    """Question by question: right with both models, only with one, or with neither."""
    ra, rb = a == y, b == y
    return {
        "both_right": int((ra & rb).sum()),
        "only_first": int((ra & ~rb).sum()),
        "only_second": int((~ra & rb).sum()),
        "both_wrong": int((~ra & ~rb).sum()),
    }


# --- External check ----------------------------------------------------------------------------
def external_questions() -> pd.DataFrame:
    """Gold dev questions with their topic, plus the out-of-scope ones of unanswerable_dev.

    The not_in_corpus and decision questions have no single right label (a question about
    EU MDR software is regulatory but outside every topic): they are predicted and listed, not
    scored.
    """
    gold = pd.read_csv(GOLD_DEV)[["qid", "question", "topic"]].rename(columns={"topic": "label"})
    gold["kind"] = "gold_dev"
    un = pd.read_csv(UNANSWERABLE_DEV)[["qid", "question", "category"]]
    un["label"] = np.where(un["category"] == "out_of_scope", router_data.OUT_OF_SCOPE_LABEL, "")
    un["kind"] = "unanswerable_" + un["category"]
    return pd.concat([gold, un.drop(columns="category")], ignore_index=True)


# --- Report ------------------------------------------------------------------------------------
def md_table(df: pd.DataFrame, index_name: str = "") -> list[str]:
    cols = [index_name, *map(str, df.columns)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx), *map(str, row.tolist())]) + " |")
    return lines


def report_markdown(r: dict, figures: dict[str, str] | None = None) -> str:
    """Report text; `figures` maps a figure key (router_plots.FIGURES) to a markdown image."""
    m = r["meta"]
    fig = figures or {}
    lines = [
        f"# Question router · {r['model']} ({r.get('step', 'step 5')})",
        "",
        f"Dataset: {m['n_questions']} questions from {m['n_groups']} groups (documents, or "
        f"out-of-scope categories) · {N_FOLDS}-fold grouped cross-validation, seed {SEED} · "
        f"commit `{m['git_commit']}`.",
        "",
        fig.get("headline", ""),
        "",
        "## Grid (same folds; best kept)",
        "",
        "| Settings | Macro-F1 | Accuracy |",
        "|---|---|---|",
    ]
    for g in r["grid"]:
        lines.append(f"| {g['settings']} | {g['macro_f1']} | {g['accuracy']} |")
    lines += [
        "",
        f"Kept: `{r['best_settings']}`. Choosing on the same folds flatters it slightly.",
        "",
        "## Cross-validated results (documents never seen in training)",
        "",
        "| Model | Macro-F1 | Accuracy |",
        "|---|---|---|",
        f"| Majority class (floor) | {r['majority']['macro_f1']} | {r['majority']['accuracy']} |",
        f"| {r['model']} | {r['cv']['macro_f1']} | {r['cv']['accuracy']} |",
        "",
        f"In plain words: for {r['cv_correct']} of {m['n_questions']} questions the router picked "
        "the topic of the document that holds the answer, without having seen that document "
        f"in training. Out-of-scope questions recognised: {r['oos_caught']}; in-scope questions "
        f"wrongly flagged as out of scope: {r['in_scope_flagged']}.",
        "",
        fig.get("per_class", ""),
        "",
        "| Label | Precision | Recall | F1 | Questions |",
        "|---|---|---|---|---|",
    ]
    for lab, v in r["per_class"].items():
        lines.append(f"| {lab} | {v['precision']} | {v['recall']} | {v['f1-score']} | {v['n']} |")
    lines += ["", "Confusion matrix (rows: true label, columns: predicted):", "",
              fig.get("confusion", ""), ""]  # fmt: skip
    lines += md_table(pd.DataFrame(r["confusion"]).loc[list(LABELS), list(LABELS)], "true \\ pred")
    lines += ["", "Accuracy by question style: " + json.dumps(r["accuracy_by_style"]), ""]
    if r.get("top_words"):
        lines += ["## Words the model relies on (final model, highest weights)", ""]
        for lab, words in r["top_words"].items():
            lines.append(f"- {lab}: {', '.join(words)}")
    ext = r["external"]
    lines += [
        "",
        "## External check: gold dev and unanswerable questions",
        "",
        f"Model trained on the whole router set. Scored questions: {ext['n_scored']} · macro-F1 "
        f"{ext['macro_f1']} · accuracy {ext['accuracy']} ({ext['correct']} of {ext['n_scored']}).",
        "",
        "Wrong on: " + (", ".join(ext["wrong"]) or "none"),
        "",
        "Not scored (no single right label): "
        + ", ".join(f"{q} -> {p}" for q, p in ext["unscored"].items()),
        "",
        "## Confidence (useful for the soft filter in step 5d)",
        "",
        fig.get("confidence", ""),
        "",
        "## Errors (cross-validation, most confident first)",
        "",
        "| qid | true | predicted | confidence | question |",
        "|---|---|---|---|---|",
    ]
    for e in r["errors"]:
        lines.append(
            f"| {e['qid']} | {e['label']} | {e['predicted']} | {e['confidence']:.2f} | "
            f"{e['question']} |"
        )
    return "\n".join(lines) + "\n"


# --- Run ---------------------------------------------------------------------------------------
MODELS = {
    "tfidf": {
        "name": "TF-IDF + logistic regression",
        "short": "TF-IDF router",
        "stem": "router_tfidf_logreg",
        "step": "step 5b",
    },
    "embeddings": {
        "name": "Embeddings (bge-small) + logistic regression",
        "short": "Embeddings router",
        "stem": "router_embeddings_logreg",
        "step": "step 5c",
    },
    "ensemble": {
        "name": "Combined router (average of TF-IDF and embeddings probabilities)",
        "short": "Combined router",
        "stem": "router_ensemble",
        "step": "step 5c",
    },
}


def evaluate_model(
    key: str,
    data: pd.DataFrame,
    styles: pd.Series,
    X,
    X_ext,
    make_model,
    grid_settings: list[dict],
    ext: pd.DataFrame | None = None,
) -> tuple[dict, pd.DataFrame, object]:
    """Grid on the grouped folds, out-of-fold scores, final model, external check.

    X / X_ext are the features of the router set and of the external questions: texts for TF-IDF,
    embedding matrices for the embeddings model. Folds depend only on labels, groups and the seed,
    so every model is scored on exactly the same splits.
    """
    y, groups = data["label"], data["doc_id"]
    splits = folds(y, groups)
    check_no_group_leak(splits, groups)

    grid = []
    for settings in grid_settings:
        oof = out_of_fold(lambda s=settings: make_model(**s), X, y, splits)
        grid.append({"settings": settings, **scores(y, oof["predicted"])})
    best = max(grid, key=lambda g: (g["macro_f1"], g["accuracy"]))["settings"]

    oof = out_of_fold(lambda: make_model(**best), X, y, splits)
    # The floor ignores the features: give it a blank column, whatever the model's input type.
    majority = out_of_fold(make_majority, np.zeros((len(y), 1)), y, splits)
    final = make_model(**best).fit(X, y)

    oos = router_data.OUT_OF_SCOPE_LABEL
    is_oos, pred_oos = y == oos, oof["predicted"] == oos
    joined = data.assign(**oof, style=styles.reindex(data.index).fillna("handwritten"))
    wrong = joined[joined["predicted"] != joined["label"]].sort_values(
        "confidence", ascending=False
    )

    ext = external_questions() if ext is None else ext.copy()
    ext["predicted"] = final.predict(X_ext)
    scored = ext[ext["label"] != ""]
    ext_ok = scored["predicted"] == scored["label"]
    unscored = ext[ext["label"] == ""]

    result = {
        "model": MODELS[key]["name"],
        "short_name": MODELS[key]["short"],
        "step": MODELS[key]["step"],
        "grid": [{**g, "settings": json.dumps(g["settings"])} for g in grid],
        "best_settings": best,
        "majority": scores(y, majority["predicted"]),
        "cv": scores(y, oof["predicted"]),
        "cv_correct": int((oof["predicted"] == y).sum()),
        "oos_caught": f"{int((is_oos & pred_oos).sum())} of {int(is_oos.sum())}",
        "in_scope_flagged": f"{int((~is_oos & pred_oos).sum())} of {int((~is_oos).sum())}",
        "per_class": per_class(y, oof["predicted"]),
        "confusion": confusion(y, oof["predicted"]).to_dict(),
        "accuracy_by_style": joined.assign(ok=joined["predicted"] == joined["label"])
        .groupby("style")["ok"]
        .mean()
        .round(3)
        .to_dict(),
        "top_words": top_words(final) if isinstance(final, Pipeline) else None,
        "external": {
            "n_scored": int(len(scored)),
            "correct": int(ext_ok.sum()),
            **scores(scored["label"], scored["predicted"]),
            "wrong": [
                f"{q} ({t} -> {p})"
                for q, t, p in scored.loc[~ext_ok, ["qid", "label", "predicted"]].itertuples(
                    index=False
                )
            ],
            "unscored": dict(zip(unscored["qid"], unscored["predicted"], strict=True)),
        },
        "errors": wrong.head(20)[["qid", "label", "predicted", "confidence", "question"]].to_dict(
            "records"
        ),
    }
    return result, joined, final


def evaluate_tfidf(data: pd.DataFrame, styles: pd.Series) -> tuple[dict, pd.DataFrame, Pipeline]:
    ext = external_questions()
    return evaluate_model(
        "tfidf", data, styles, data["question"], ext["question"], make_tfidf, TFIDF_GRID, ext
    )


def evaluate_embeddings(
    data: pd.DataFrame, styles: pd.Series, embed_fn=embed_questions
) -> tuple[dict, pd.DataFrame, LogisticRegression]:
    ext = external_questions()
    vectors = embed_fn(data["question"].tolist() + ext["question"].tolist())
    X, X_ext = vectors[: len(data)], vectors[len(data) :]
    return evaluate_model(
        "embeddings", data, styles, X, X_ext, make_embedding_logreg, EMBED_GRID, ext
    )


def evaluate_ensemble(
    data: pd.DataFrame,
    styles: pd.Series,
    tfidf_settings: dict,
    embed_settings: dict,
    embed_fn=embed_questions,
) -> tuple[dict, pd.DataFrame, ProbabilityAverage]:
    ext = external_questions()
    vectors = embed_fn(data["question"].tolist() + ext["question"].tolist())
    X = Pair(data["question"], vectors[: len(data)])
    X_ext = Pair(ext["question"], vectors[len(data) :])

    def make(weight=0.5):
        return ProbabilityAverage(tfidf_settings, embed_settings, weight)

    return evaluate_model("ensemble", data, styles, X, X_ext, make, [{"weight": 0.5}], ext)


def choose_router(results: dict[str, dict]) -> tuple[str, str]:
    """Decision rule fixed before the run (step 5c): which router goes into step 5d.

    The combination is kept only if it beats the embeddings router on documents never seen
    (macro-F1) AND is not worse on the external check (questions right). Otherwise the embeddings
    router is kept: best on the main measure and fewest in-scope questions flagged out of scope.
    """
    e, c = results["embeddings"], results.get("ensemble")
    if c is None:
        return "embeddings", "only TF-IDF and embeddings evaluated"
    better_cv = c["cv"]["macro_f1"] > e["cv"]["macro_f1"]
    not_worse_ext = c["external"]["correct"] >= e["external"]["correct"]
    if better_cv and not_worse_ext:
        return "ensemble", (
            f"combined macro-F1 {c['cv']['macro_f1']} > {e['cv']['macro_f1']} on unseen documents "
            f"and external {c['external']['correct']} >= {e['external']['correct']} right"
        )
    return "embeddings", (
        f"combined router: macro-F1 {c['cv']['macro_f1']} vs {e['cv']['macro_f1']}, external "
        f"{c['external']['correct']} vs {e['external']['correct']} right: rule not met"
    )


def comparison_markdown(results: dict[str, dict], preds: dict[str, pd.DataFrame],
                        figures: list[str]) -> str:  # fmt: skip
    keys = [k for k in MODELS if k in results]
    rs = [results[k] for k in keys]
    y = preds["tfidf"]["label"]
    c = compare_predictions(y, preds["tfidf"]["predicted"], preds["embeddings"]["predicted"])

    def row(name, fn):
        return f"| {name} | " + " | ".join(str(fn(r)) for r in rs) + " |"

    n = len(y)
    title_models = " vs ".join(MODELS[k]["short"].replace(" router", "") for k in keys)
    lines = [
        f"# Question router · {title_models} (step 5c)",
        "",
        f"Same {n} questions, same 4 grouped folds (documents never seen in training), same "
        "logistic regression and class weighting: only the features change. The combined router "
        "averages the other two's probabilities (fixed 50/50, settings as already chosen).",
        "",
        *[f"{f}\n" for f in figures],
        "| Measure | " + " | ".join(MODELS[k]["short"] for k in keys) + " |",
        "|---|" + "---|" * len(keys),
        row("Macro-F1, documents never seen", lambda r: r["cv"]["macro_f1"]),
        row(f"Questions right (of {n})", lambda r: r["cv_correct"]),
        row("Macro-F1, new questions on known documents", lambda r: r["external"]["macro_f1"]),
        row("External questions right",
            lambda r: f"{r['external']['correct']} of {r['external']['n_scored']}"),
        row("Out-of-scope recognised", lambda r: r["oos_caught"]),
        row("In-scope wrongly flagged out of scope", lambda r: r["in_scope_flagged"]),
        row("Accuracy, short questions", lambda r: r["accuracy_by_style"].get("short")),
        row("Accuracy, situation questions", lambda r: r["accuracy_by_style"].get("situation")),
        row("Settings", lambda r: f"`{json.dumps(r['best_settings'])}`"),
        "",
        "TF-IDF vs embeddings, question by question (cross-validation): "
        f"right with both {c['both_right']}, only with TF-IDF {c['only_first']}, only with "
        f"embeddings {c['only_second']}, with neither {c['both_wrong']}.",
        "",
    ]  # fmt: skip
    if "ensemble" in results:
        chosen, reason = choose_router(results)
        lines += [
            "## Decision (rule fixed before the run)",
            "",
            "Keep the combined router only if it beats the embeddings router on documents never "
            "seen and is not worse on the external check; otherwise keep the embeddings router.",
            "",
            f"**Router for step 5d: {MODELS[chosen]['short']}** ({reason}). The combined router "
            "is a third choice made on the same folds, which flatters it slightly.",
            "",
        ]
    lines.append("Per-model details: " + ", ".join(f"`{MODELS[k]['stem']}.md`" for k in keys) + ".")
    return "\n".join(lines) + "\n"


def run_metadata(data: pd.DataFrame) -> dict:
    return {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(),
        "seed": SEED,
        "n_folds": N_FOLDS,
        "n_questions": int(len(data)),
        "n_groups": int(data["doc_id"].nunique()),
        "generated_sha256": sha256_of(router_data.GENERATED),
        "out_of_scope_sha256": sha256_of(router_data.OUT_OF_SCOPE),
        "python": platform.python_version(),
        "libraries": {lib: version(lib) for lib in ("scikit-learn", "numpy", "pandas")},
    }


def write_model_outputs(key: str, result: dict, joined: pd.DataFrame, final) -> None:
    import joblib

    from regqa import plots, router_plots

    stem = MODELS[key]["stem"]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{stem}.json").write_text(json.dumps(result, indent=2, default=str), "utf-8")
    joined.to_csv(REPORT_DIR / f"{stem}_predictions.csv", index=False)
    figs = router_plots.make_all(stem)  # figures first, so the report can embed them
    images = {
        k: plots.md_image(path, REPORT_DIR, k.replace("_", " "))
        for k, path in zip(router_plots.MODEL_FIGURES, figs, strict=True)
    }
    (REPORT_DIR / f"{stem}.md").write_text(report_markdown(result, images), "utf-8")
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_DIR / f"{stem}.joblib")  # not on Git (*.joblib in .gitignore)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Question router.")
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("evaluate", help="grouped cross-validation, report and final model")
    ev.add_argument("--model", choices=[*MODELS, "all"], default="all")
    args = parser.parse_args(argv)

    data = router_data.load_dataset()
    raw = pd.read_csv(router_data.GENERATED, dtype=str, keep_default_na=False)
    styles = data["qid"].map(dict(zip(raw["qid"], raw["style"], strict=True)))
    meta = run_metadata(data)
    evaluators = {"tfidf": evaluate_tfidf, "embeddings": evaluate_embeddings}
    keys = list(MODELS) if args.model == "all" else [args.model]
    if "ensemble" in keys:  # needs both components' chosen settings
        keys = list(dict.fromkeys(["tfidf", "embeddings", *keys]))
    results, preds = {}, {}
    for key in keys:
        print(f"Evaluating {MODELS[key]['name']} ...")
        if key == "ensemble":
            result, joined, final = evaluate_ensemble(
                data, styles, results["tfidf"]["best_settings"],
                results["embeddings"]["best_settings"],
            )  # fmt: skip
        else:
            result, joined, final = evaluators[key](data, styles)
        result["meta"] = meta
        if key in ("embeddings", "ensemble"):
            from regqa import embed

            result["meta"] = {**meta, "embedding_model": embed.model_name_from_env(),
                              "libraries": {**meta["libraries"],
                                            "sentence-transformers": version("sentence-transformers")}}  # fmt: skip
        write_model_outputs(key, result, joined, final)
        results[key], preds[key] = result, joined
        print(f"  macro-F1 {result['cv']['macro_f1']} (documents never seen), "
              f"{result['external']['macro_f1']} (external check)")  # fmt: skip

    if {"tfidf", "embeddings"} <= set(results):
        from regqa import plots, router_plots

        figs = router_plots.make_comparison(results)
        images = [plots.md_image(f, REPORT_DIR, "router comparison") for f in figs]
        md = comparison_markdown(results, preds, images)
        (REPORT_DIR / "router_comparison.md").write_text(md, "utf-8")
        print("\n" + md)
    else:
        print((REPORT_DIR / f"{MODELS[keys[0]]['stem']}.md").read_text("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
