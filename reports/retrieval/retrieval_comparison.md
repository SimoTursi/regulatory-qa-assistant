# Retrieval comparison · BM25 vs embeddings vs hybrid (step 3b)

**Decision:** the hybrid retriever (BM25 + embeddings, Reciprocal Rank Fusion) is the default for the next steps.
It ranks the right passage first in 25 of 43 dev questions (BM25: 18) and finds it in the top 10 in 39 of 43
(BM25: 36). At top 5 it finds 3 fewer than BM25 (32 vs 35), a difference within the noise of a 43-question set.

<!-- figures:start -->

![hit@k by retriever](figures/retrieval_hit_at_k.png)

![rank of the right passage](figures/retrieval_rank_buckets.png)

<!-- figures:end -->

## Setup

| Item | Value |
|---|---|
| Gold set | `data/eval/gold_dev.csv`, 43 dev questions: 33 drafted from the documents, 10 specialist-style (`spec-*`, written before looking up the answer) |
| Relevance | a chunk is relevant if it is in the gold document and contains the verbatim evidence quote |
| Chunks | chunker 1.2, 1,378 chunks (300 words max, 50 overlap) |
| BM25 | `rank-bm25` Okapi, k1 = 1.5, b = 0.75, heading + text, no stemming |
| Embeddings | `BAAI/bge-small-en-v1.5` (33.4M parameters, 384 dimensions, MIT licence), CPU, normalised vectors, cosine similarity, BGE query instruction on questions only. 34 of 1,378 chunks exceed 512 tokens and are truncated |
| Hybrid | Reciprocal Rank Fusion: score = Σ 1 / (60 + rank) over the two retrievers. Uses ranks only, so no score scaling or weight tuning |
| Run metadata | `*_gold_dev.json` next to this file (timestamp, git commit, gold and chunks SHA-256, library versions) |

## Results

| Metric | BM25 | Embeddings | Hybrid |
|---|---|---|---|
| hit@1 | 0.419 | 0.442 | **0.581** |
| hit@3 | **0.721** | 0.628 | 0.698 |
| hit@5 | **0.814** | 0.721 | 0.744 |
| hit@10 | 0.837 | 0.791 | **0.907** |
| MRR@10 | 0.584 | 0.553 | **0.665** |
| doc_hit@5 | **1.000** | 0.930 | 0.977 |
| Right passage in the top 5 | **35 of 43** | 31 of 43 | 32 of 43 |

By subset (right passage at rank 1 / in the top 5):

| Subset | BM25 | Embeddings | Hybrid |
|---|---|---|---|
| 33 drafted questions | 15 / 27 | 14 / 24 | 18 / 25 |
| 10 specialist-style questions | 3 / 8 | 5 / 7 | 7 / 7 |

The drafted questions share words with their passages, which favours BM25. On the specialist-style questions
the semantic retrievers do better at rank 1. The per-question ranks are in `comparison_gold_dev.md`.

## What we learned

1. **The two methods fail on different questions, so fusion helps.** BM25 misses synonyms and acronyms
   (gmp-03 "kept"/"retained", pv-02 "ICSR"); embeddings find them (gmp-03 rank 5, csv-08 rank 1). Embeddings
   miss exact-term questions that BM25 gets at rank 1 (gmp-06, sub-04).
2. **Embeddings suffer from topic dilution in multi-section chunks.** The questions they miss are all in
   chunks that merge several short subsections, with the answer in the middle or at the end. Examples:
   gmp-04 (ICH Q7 9.34–9.44, evidence at 81% of the chunk), gcp-03 (E6(R3) 9–9.6), spec-07 (E6(R3)
   2.3.2–2.4.2), csv-02 and spec-01 (Annex 11 10–11, 13–14). Truncation is not the cause: all these chunks
   are under 512 tokens. One vector for several topics resembles none of them strongly. BM25 is less affected
   because one matching term anywhere in the chunk is enough.
3. **Neither method understands jurisdiction.** For spec-01 ("… in the EU?"), BM25 ranks FDA Part 11 above
   EU Annex 11 and the embeddings do not show Annex 11 in the top 10. This calls for metadata filtering and the
   question router (step 5).
4. **Embeddings measure "aboutness", not "answers the question".** In `exercises/02_embeddings_basics.py`,
   "Batch records batch records batch records." scores 0.805 against a retention question, almost as high as
   the real answer (0.823), and a negated sentence scores 0.881 against its opposite. Retrieval can only find
   candidate passages. Checking what they say is the job of the generation step and, finally, of the human
   reviewer, so the app must show the passages.

**Missed by all three (not in the top 10):** gcp-03, pv-04, spec-02, spec-07.

## Options not applied yet (candidate improvements after the end-to-end version)

| Option | Expected effect | Cost |
|---|---|---|
| Pass more passages to the LLM (e.g. 8–10 instead of 5) | Uses the hybrid's stronger top 10 (39 of 43) | Longer prompts; small at Haiku prices; check effect on citation accuracy |
| Cross-encoder reranker on the hybrid top 20 | Reads question and passage together, less affected by dilution | One more model (about 100–300 MB), slower queries |
| Smaller, section-level chunks for embeddings | Attacks dilution at the source | Re-chunking, re-embedding and re-evaluating everything |
| Metadata filter by region/issuer, router | Fixes wrong-jurisdiction results | Step 5 |

## Limits

- 43 questions, all written with knowledge of the corpus (33 by the developer from the passages, 10
  specialist-style, still to be reviewed by Simone). A difference of 3 questions is about 7 percentage points
  and is not statistically meaningful.
- These are dev results, used to choose the retriever. The final numbers will come from a separate test set
  written later by Simone and used once.
- The ICH E6(R3) glossary and title pages often rank high on definition and acronym questions. No special
  handling yet.
