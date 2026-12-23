# Answer evaluation · dev questions (43 answerable + 13 unanswerable, 3 repeat(s))

Model `claude-haiku-5-5`, prompt 1.0, retriever `hybrid_rrf(k=60: bm25(k1=1.5,b=0.75) + embeddings(BAAI/bge-small-en-v1.5))`, k = 5, run 20261223T162907Z, commit `db2fa81-dirty`. Shares are over all runs (questions × repeats).

| Measure | Result |
|---|---|
| Answerable: answered | 88% |
| Answerable: answered **and** cited the gold passage | 73% |
| Answerable: gold passage among the 5 retrieved | 74% |
| Answerable: cited the gold passage when it was retrieved | 100% |
| Unanswerable: correctly declined | 97% |
| Invented citations (blocked by validation) | 0 |
| Uncited statements (blocked by validation) | 6 |
| Runs with errors | 0 |
| Questions with the same status in every repeat | 88% |
| Latency median / p90 | 1.8 s / 4.8 s |
| Estimated cost of this run | $0.125 (assumed prices) |

Outcomes on answerable questions (runs):

- answered_cites_gold: 94
- answered_other_passages: 20
- invalid: 6
- refused_gold_not_retrieved: 9

Correct refusals by category:

- decision: 100%
- not_in_corpus: 94%
- out_of_scope: 100%

Status changed between repeats: csv-03, csv-06, gmp-03, gmp-04, nic-02, spec-01, spec-07

## Baseline without retrieval (same model, no passages, 1 run)

- Answerable questions answered: 95%, with 0 verifiable citations
- Unanswerable questions correctly declined: 46%
- Answered anyway: dec-01, dec-02, nic-02, nic-03, nic-04, nic-05, nic-06
