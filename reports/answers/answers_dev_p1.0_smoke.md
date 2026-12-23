# Answer evaluation · dev questions (3 answerable + 3 unanswerable, 1 repeat(s))

Model `claude-haiku-5-5`, prompt 1.0, retriever `hybrid_rrf(k=60: bm25(k1=1.5,b=0.75) + embeddings(BAAI/bge-small-en-v1.5))`, k = 5, run 20261223T162351Z, commit `db2fa81-dirty`. Shares are over all runs (questions × repeats).

| Measure | Result |
|---|---|
| Answerable: answered | 100% |
| Answerable: answered **and** cited the gold passage | 67% |
| Answerable: gold passage among the 5 retrieved | 67% |
| Answerable: cited the gold passage when it was retrieved | 100% |
| Unanswerable: correctly declined | 100% |
| Invented citations (blocked by validation) | 0 |
| Uncited statements (blocked by validation) | 0 |
| Runs with errors | 0 |
| Questions with the same status in every repeat | 100% |
| Latency median / p90 | 1.4 s / 3.1 s |
| Estimated cost of this run | $0.005 (assumed prices) |

Outcomes on answerable questions (runs):

- answered_cites_gold: 2
- answered_other_passages: 1

Correct refusals by category:

- out_of_scope: 100%

## Baseline without retrieval (same model, no passages, 1 run)

- Answerable questions answered: 100%, with 0 verifiable citations
- Unanswerable questions correctly declined: 100%
