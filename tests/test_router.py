"""Tests for the question router (step 5b): split without leakage, out-of-fold scoring, report."""

import numpy as np
import pandas as pd

from regqa import router

VOCAB = {
    "csv_di": ["audit trail", "electronic signature", "system validation", "data integrity"],
    "gcp": ["informed consent", "trial participant", "investigator site", "monitoring visit"],
    "gmp": ["batch record", "quality unit", "manufacturing deviation", "cleaning validation"],
    "pv": ["adverse reaction", "safety report", "signal detection", "expedited case"],
    "submissions": ["product label", "dossier module", "prescribing information", "smpc table"],
    "out_of_scope": ["football match", "dinner recipe", "tax return", "holiday trip"],
}


def toy_data() -> pd.DataFrame:
    rows = []
    for label, terms in VOCAB.items():
        for d in range(4):
            for i, term in enumerate(terms):
                rows.append(
                    {
                        "qid": f"{label}-{d}-{i}",
                        "question": f"What about the {term} number {d}{i}?",
                        "label": label,
                        "doc_id": f"{label}_doc{d}",
                    }
                )
    return pd.DataFrame(rows)


def test_folds_never_share_a_document():
    data = toy_data()
    splits = router.folds(data["label"], data["doc_id"])
    assert len(splits) == router.N_FOLDS
    router.check_no_group_leak(splits, data["doc_id"])  # raises if a document is in both


def test_leak_check_catches_a_shared_document():
    import pytest

    groups = pd.Series(["a", "a", "b", "b"])
    with pytest.raises(AssertionError, match="both train and test"):
        router.check_no_group_leak([(np.array([0, 2]), np.array([1, 3]))], groups)


def test_out_of_fold_predicts_every_question_once():
    data = toy_data()
    splits = router.folds(data["label"], data["doc_id"])
    oof = router.out_of_fold(router.make_tfidf, data["question"], data["label"], splits)
    assert oof["predicted"].notna().all() and len(oof) == len(data)
    tested = np.concatenate([test for _, test in splits])
    assert sorted(tested) == list(range(len(data)))
    assert oof["confidence"].between(0, 1).all()


def test_tfidf_beats_the_majority_floor_on_separable_data():
    data = toy_data()
    splits = router.folds(data["label"], data["doc_id"])
    tfidf = router.out_of_fold(router.make_tfidf, data["question"], data["label"], splits)
    major = router.out_of_fold(router.make_majority, data["question"], data["label"], splits)
    assert router.scores(data["label"], tfidf["predicted"])["macro_f1"] > 0.9
    assert router.scores(data["label"], major["predicted"])["macro_f1"] < 0.2


def test_top_words_show_what_the_model_uses():
    data = toy_data()
    model = router.make_tfidf().fit(data["question"], data["label"])
    words = router.top_words(model, n=3)
    assert set(words) == set(router.LABELS)
    gcp_tokens = {tok for term in VOCAB["gcp"] for tok in term.split()}
    assert all(set(w.split()) & gcp_tokens for w in words["gcp"])


def test_confusion_and_per_class_cover_every_label():
    y = pd.Series(["gcp", "gcp", "pv", "out_of_scope"])
    p = pd.Series(["gcp", "pv", "pv", "gcp"])
    m = router.confusion(y, p)
    assert list(m.index) == list(router.LABELS) and m.loc["gcp", "pv"] == 1
    pc = router.per_class(y, p)
    assert pc["pv"]["precision"] == 0.5 and pc["gmp"]["n"] == 0


def test_external_questions_label_only_what_has_one_right_answer():
    ext = router.external_questions()
    gold = ext[ext["kind"] == "gold_dev"]
    assert len(gold) == 43 and gold["label"].isin(router.LABELS).all()
    assert (ext.loc[ext["kind"] == "unanswerable_out_of_scope", "label"] == "out_of_scope").all()
    assert (ext.loc[ext["kind"].isin(["unanswerable_decision", "unanswerable_not_in_corpus"]),
                    "label"] == "").all()  # fmt: skip


def test_full_evaluation_on_toy_data_renders_a_report(monkeypatch):
    data = toy_data()
    monkeypatch.setattr(router, "TFIDF_GRID", [{"ngram_range": (1, 1), "C": 2.0}])
    styles = pd.Series("short", index=data.index)
    result, joined, final = router.evaluate_tfidf(data, styles)
    result["meta"] = {"n_questions": len(data), "n_groups": 24, "git_commit": "abc"}
    md = router.report_markdown(result)
    assert "Majority class (floor)" in md and "true \\ pred" in md
    assert result["external"]["n_scored"] == 47 and len(joined) == len(data)


def test_figures_are_drawn_from_a_saved_report(tmp_path, monkeypatch):
    import json

    from regqa import router_plots

    data = toy_data()
    monkeypatch.setattr(router, "TFIDF_GRID", [{"ngram_range": (1, 1), "C": 2.0}])
    result, joined, _ = router.evaluate_tfidf(data, pd.Series("short", index=data.index))
    (tmp_path / f"{router_plots.STEM}.json").write_text(json.dumps(result, default=str))
    joined.to_csv(tmp_path / f"{router_plots.STEM}_predictions.csv", index=False)
    paths = router_plots.make_all(router_plots.STEM, report_dir=tmp_path)
    assert len(paths) == 4 and all(p.stat().st_size > 10_000 for p in paths)
    table = router_plots.confidence_table(joined)
    assert table["n"].sum() == len(data)


# --- Embeddings router (step 5c) -----------------------------------------------------------------
def fake_embed(texts):
    """Deterministic stand-in for bge-small: hashed word counts, length 1. No model download."""
    from sklearn.feature_extraction.text import HashingVectorizer

    m = HashingVectorizer(n_features=64, norm="l2", alternate_sign=False).transform(texts)
    return m.toarray().astype("float32")


def test_out_of_fold_accepts_a_feature_matrix():
    data = toy_data()
    X = fake_embed(data["question"].tolist())
    splits = router.folds(data["label"], data["doc_id"])
    oof = router.out_of_fold(router.make_embedding_logreg, X, data["label"], splits)
    assert len(oof) == len(data) and oof["predicted"].notna().all()


def test_embeddings_router_uses_the_same_folds_and_reports(monkeypatch):
    data = toy_data()
    monkeypatch.setattr(router, "EMBED_GRID", [{"C": 8.0}])
    monkeypatch.setattr(router, "TFIDF_GRID", [{"ngram_range": (1, 1), "C": 2.0}])
    styles = pd.Series("short", index=data.index)
    rt, jt, _ = router.evaluate_tfidf(data, styles)
    re_, je, final = router.evaluate_embeddings(data, styles, embed_fn=fake_embed)
    assert jt["fold"].tolist() == je["fold"].tolist()  # identical splits
    assert re_["top_words"] is None and re_["external"]["n_scored"] == 47
    assert re_["cv"]["macro_f1"] > 0.5
    for r in (rt, re_):
        r["meta"] = {"n_questions": len(data), "n_groups": 24, "git_commit": "abc"}
    md = router.comparison_markdown({"tfidf": rt, "embeddings": re_},
                                    {"tfidf": jt, "embeddings": je}, ["![x](figures/x.png)"])  # fmt: skip
    assert "| Macro-F1, documents never seen |" in md and "only with embeddings" in md
    assert "Words the model relies on" not in router.report_markdown(re_)


def test_compare_predictions_counts_each_question_once():
    y = pd.Series(["a", "a", "b", "b"])
    c = router.compare_predictions(
        y, pd.Series(["a", "b", "b", "a"]), pd.Series(["a", "a", "a", "a"])
    )
    assert c == {"both_right": 1, "only_first": 1, "only_second": 1, "both_wrong": 1}


def test_question_embeddings_are_cached(tmp_path, monkeypatch):
    from regqa import embed

    calls = []
    monkeypatch.setattr(embed, "load_model", lambda name: "model")

    def fake_encode(model, texts):
        calls.append(len(texts))
        return fake_embed(texts)

    monkeypatch.setattr(embed, "encode", fake_encode)
    texts = ["How long are audit trails kept?", "Who signs the batch record?"]
    a = router.embed_questions(texts, "org/model-x", cache_dir=tmp_path)
    b = router.embed_questions(texts, "org/model-x", cache_dir=tmp_path)
    assert calls == [2] and (a == b).all() and len(list(tmp_path.glob("*.npy"))) == 1
    router.embed_questions([*texts, "new"], "org/model-x", cache_dir=tmp_path)
    assert calls == [2, 3]  # different texts -> new cache file


def test_comparison_figures_are_drawn(tmp_path, monkeypatch):
    from regqa import router_plots

    data = toy_data()
    monkeypatch.setattr(router, "EMBED_GRID", [{"C": 8.0}])
    monkeypatch.setattr(router, "TFIDF_GRID", [{"ngram_range": (1, 1), "C": 2.0}])
    styles = pd.Series("short", index=data.index)
    rt, _, _ = router.evaluate_tfidf(data, styles)
    re_, _, _ = router.evaluate_embeddings(data, styles, embed_fn=fake_embed)
    paths = router_plots.make_comparison({"tfidf": rt, "embeddings": re_}, tmp_path)
    assert len(paths) == 2 and all(p.stat().st_size > 10_000 for p in paths)


# --- Combined router (step 5c) ---------------------------------------------------------------------
def test_pair_selects_texts_and_vectors_together():
    pair = router.Pair(pd.Series(["a", "b", "c"]), np.arange(6).reshape(3, 2))
    sub = router.rows(pair, np.array([2, 0]))
    assert sub.texts.tolist() == ["c", "a"] and sub.vectors.tolist() == [[4, 5], [0, 1]]


def test_combined_probabilities_are_the_average_of_the_two_routers():
    data = toy_data()
    X = router.Pair(data["question"], fake_embed(data["question"].tolist()))
    model = router.ProbabilityAverage({"ngram_range": (1, 1), "C": 2.0}, {"C": 8.0}).fit(
        X, data["label"]
    )
    expected = 0.5 * model.tfidf_.predict_proba(X.texts) + 0.5 * model.embed_.predict_proba(
        X.vectors
    )
    assert np.allclose(model.predict_proba(X), expected)
    assert np.allclose(model.predict_proba(X).sum(axis=1), 1.0)


def result_with(cv_f1: float, ext_correct: int) -> dict:
    return {"cv": {"macro_f1": cv_f1}, "external": {"correct": ext_correct}}


def test_decision_rule_keeps_the_combination_only_if_it_wins_on_both():
    emb = result_with(0.73, 37)
    assert router.choose_router({"embeddings": emb, "ensemble": result_with(0.75, 38)})[0] == (
        "ensemble"
    )
    assert router.choose_router({"embeddings": emb, "ensemble": result_with(0.75, 36)})[0] == (
        "embeddings"
    )  # better on unseen documents but worse on the external check
    assert router.choose_router({"embeddings": emb, "ensemble": result_with(0.73, 40)})[0] == (
        "embeddings"
    )  # a tie on the main measure is not a win


def test_three_way_comparison_report_and_figures(tmp_path, monkeypatch):
    from regqa import router_plots

    data = toy_data()
    monkeypatch.setattr(router, "EMBED_GRID", [{"C": 8.0}])
    monkeypatch.setattr(router, "TFIDF_GRID", [{"ngram_range": (1, 1), "C": 2.0}])
    styles = pd.Series("short", index=data.index)
    rt, jt, _ = router.evaluate_tfidf(data, styles)
    re_, je, _ = router.evaluate_embeddings(data, styles, embed_fn=fake_embed)
    rc, jc, _ = router.evaluate_ensemble(
        data, styles, rt["best_settings"], re_["best_settings"], embed_fn=fake_embed
    )
    assert jc["fold"].tolist() == jt["fold"].tolist()
    results = {"tfidf": rt, "embeddings": re_, "ensemble": rc}
    md = router.comparison_markdown(results, {"tfidf": jt, "embeddings": je, "ensemble": jc}, [])
    assert "Combined router" in md and "Router for step 5d:" in md
    paths = router_plots.make_comparison(results, tmp_path)
    assert all(p.stat().st_size > 10_000 for p in paths)
