# Answer evaluation · dev questions (43 answerable + 13 unanswerable, 3 repeat(s))

Model `claude-haiku-5-5`, prompt 1.1, retriever `hybrid_rrf(k=60: bm25(k1=1.5,b=0.75) + embeddings(BAAI/bge-small-en-v1.5))`, k = 5, run 20261223T165046Z, commit `db2fa81-dirty`. Shares are over all runs (questions × repeats).

<!-- figures:start -->

![outcomes of answerable questions](figures/answers_outcomes_p1.1.png)

![refusals with and without retrieval](figures/answers_rag_vs_no_rag_p1.1.png)

![prompt v1.0 vs v1.1](figures/answers_prompt_versions.png)

<!-- figures:end -->

| Measure | Result |
|---|---|
| Answerable: answered | 90% |
| Answerable: answered **and** cited the gold passage | 74% |
| Answerable: gold passage among the 5 retrieved | 74% |
| Answerable: cited the gold passage when it was retrieved | 100% |
| Unanswerable: correctly declined | 97% |
| Invented citations (blocked by validation) | 0 |
| Uncited statements (blocked by validation) | 0 |
| Runs with errors | 0 |
| Questions with the same status in every repeat | 96% |
| Latency median / p90 | 1.9 s / 3.6 s |
| Estimated cost of this run | $0.129 (assumed prices) |

Outcomes on answerable questions (runs):

- answered_cites_gold: 96
- answered_other_passages: 20
- refused_gold_not_retrieved: 13

Correct refusals by category:

- decision: 100%
- not_in_corpus: 94%
- out_of_scope: 100%

Status changed between repeats: gmp-04, nic-02

## Baseline without retrieval (same model, no passages, 1 run)

- Answerable questions answered: 98%, with 0 verifiable citations
- Unanswerable questions correctly declined: 38%
- Answered anyway: dec-01, dec-02, nic-01, nic-02, nic-03, nic-04, nic-05, nic-06
