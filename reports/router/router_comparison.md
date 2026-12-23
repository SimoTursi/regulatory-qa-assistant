# Question router · TF-IDF vs Embeddings vs Combined (step 5c)

Same 547 questions, same 4 grouped folds (documents never seen in training), same logistic regression and class weighting: only the features change. The combined router averages the other two's probabilities (fixed 50/50, settings as already chosen).

![router comparison](figures/router_comparison_headline.png)

![router comparison](figures/router_comparison_per_class.png)

| Measure | TF-IDF router | Embeddings router | Combined router |
|---|---|---|---|
| Macro-F1, documents never seen | 0.676 | 0.735 | 0.726 |
| Questions right (of 547) | 369 | 397 | 395 |
| Macro-F1, new questions on known documents | 0.897 | 0.783 | 0.819 |
| External questions right | 42 of 47 | 37 of 47 | 39 of 47 |
| Out-of-scope recognised | 46 of 60 | 51 of 60 | 49 of 60 |
| In-scope wrongly flagged out of scope | 24 of 487 | 6 of 487 | 11 of 487 |
| Accuracy, short questions | 0.612 | 0.692 | 0.679 |
| Accuracy, situation questions | 0.713 | 0.729 | 0.741 |
| Settings | `{"ngram_range": [1, 1], "C": 0.5}` | `{"C": 2.0}` | `{"weight": 0.5}` |

TF-IDF vs embeddings, question by question (cross-validation): right with both 318, only with TF-IDF 51, only with embeddings 79, with neither 99.

## Decision (rule fixed before the run)

Keep the combined router only if it beats the embeddings router on documents never seen and is not worse on the external check; otherwise keep the embeddings router.

**Router for step 5d: Embeddings router** (combined router: macro-F1 0.726 vs 0.735, external 39 vs 37 right: rule not met). The combined router is a third choice made on the same folds, which flatters it slightly.

Per-model details: `router_tfidf_logreg.md`, `router_embeddings_logreg.md`, `router_ensemble.md`.
