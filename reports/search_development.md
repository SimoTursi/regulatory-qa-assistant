# Search results

![right passage in top 5](figures/search_development.png)

## Curated questions (development): 43

The search in the app put the right passage in the top 5 for **32 of 43** questions (74%, 95% interval 60% to 85%). Target: 80%.

| Search | top 1 | top 5 | top 10 | MRR@10 |
|---|---|---|---|---|
| Keywords (BM25) | 18 (42%) | 35 (81%) | 36 (84%) | 0.584 |
| Embeddings | 19 (44%) | 31 (72%) | 34 (79%) | 0.553 |
| Hybrid (in the app) | 25 (58%) | 32 (74%) | 39 (91%) | 0.665 |

## Generated questions (development): 196

The search in the app put the right passage in the top 5 for **157 of 196** questions (80%, 95% interval 74% to 85%). Target: 80%.

| Search | top 1 | top 5 | top 10 | MRR@10 |
|---|---|---|---|---|
| Keywords (BM25) | 96 (49%) | 144 (73%) | 163 (83%) | 0.595 |
| Embeddings | 89 (45%) | 142 (72%) | 159 (81%) | 0.570 |
| Hybrid (in the app) | 102 (52%) | 157 (80%) | 169 (86%) | 0.638 |

## Limits

- Generated questions were written by an LLM from one passage each, two per passage. Only that passage counts as right, so another passage that also answers is counted as a miss.
- No question comes from a real specialist.
