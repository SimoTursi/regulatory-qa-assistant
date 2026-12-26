# Data overview

24 documents, 1,378 passages. Each table below is one SQL query in [`data_overview.py`](../src/regqa/measure/data_overview.py).

## 1. Who wrote the guidelines?

ICH contributes the most passages (42.5%).

| issuer | documents | passages | share pct |
|---|---|---|---|
| ICH | 10 | 586 | 42.5 |
| EMA | 4 | 448 | 32.5 |
| FDA | 6 | 240 | 17.4 |
| European Commission | 4 | 104 | 7.5 |

## 2. Is the library balanced?

No. 6 of 24 documents hold at least half of the passages, and EMA GVP Module VI alone holds 267 (19%). Long documents have more chances to appear in the results.

![passages per document](figures/data_passages_per_document.png)

| document | topic | passages | cumulative pct |
|---|---|---|---|
| EMA GVP Module VI | Pharmacovigilance | 267 | 19.4 |
| ICH E6(R3) | Clinical trials (GCP) | 154 | 30.6 |
| EMA Computerised Systems in Clinical Trials | Computerised systems | 102 | 38.0 |
| ICH M4E(R2) | Submissions | 94 | 44.8 |
| ICH Q7 | Manufacturing (GMP) | 71 | 49.9 |
| EC SmPC Guideline | Submissions | 66 | 54.7 |
| FDA Electronic Systems in Clinical Investigations Q&A | Computerised systems | 64 | 59.4 |
| FDA PLR Labeling Guidance | Submissions | 61 | 63.8 |
| ICH E8(R1) | Clinical trials (GCP) | 51 | 67.5 |
| ICH Q9(R1) | Manufacturing (GMP) | 45 | 70.8 |
| FDA AI Regulatory Decision-Making (draft) | Computerised systems | 44 | 73.9 |
| ICH E2D(R1) | Pharmacovigilance | 44 | 77.1 |
| EMA GVP Module IX | Pharmacovigilance | 43 | 80.3 |
| ICH E9(R1) | Clinical trials (GCP) | 42 | 83.3 |
| ICH M4(R4) | Submissions | 38 | 86.1 |
| EMA AI Reflection Paper | Computerised systems | 36 | 88.7 |
| FDA Data Integrity Q&A | Computerised systems | 30 | 90.9 |
| ICH Q10 | Manufacturing (GMP) | 25 | 92.7 |
| ICH E2A | Pharmacovigilance | 22 | 94.3 |
| FDA Risk-Based Monitoring Q&A | Clinical trials (GCP) | 21 | 95.8 |
| FDA Part 11 Guidance | Computerised systems | 20 | 97.2 |
| EU GMP Annex 11 | Computerised systems | 14 | 98.3 |
| EU GMP Chapter 4 | Manufacturing (GMP) | 13 | 99.2 |
| EU GMP Annex 22 (draft) | Computerised systems | 11 | 100.0 |

## 3. Where does the search struggle?

The lowest result is Pharmacovigilance: 27 of 40 development questions with the right passage in the top 5.

![search result by topic](figures/data_search_by_topic.png)

| topic | passages | questions | found in top 5 | found pct |
|---|---|---|---|---|
| Pharmacovigilance | 376 | 40 | 27 | 67.5 |
| Computerised systems | 321 | 36 | 26 | 72.2 |
| Clinical trials (GCP) | 268 | 40 | 32 | 80.0 |
| Manufacturing (GMP) | 154 | 40 | 36 | 90.0 |
| Submissions | 259 | 40 | 36 | 90.0 |

With about 40 questions per topic these differences are indicative. The table shows where to look first, not why it happens.
