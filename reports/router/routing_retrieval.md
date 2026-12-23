# Router in the live flow: retrieval with vs without it (step 5d)

Gold dev set (43 questions, never used to train the router) · hybrid retriever · embeddings router, threshold 0.6 fixed before this run · commit `7b564d6-dirty`.

![router effect on retrieval](figures/routing_retrieval_hits.png)

![router effect on retrieval](figures/routing_retrieval_filters.png)

| Right passage found | Without router | With router (threshold 0.6) |
|---|---|---|
| In 1st place | 25 of 43 | 25 of 43 |
| In the top 5 (what the model sees) | 32 of 43 | 32 of 43 |
| In the top 10 | 39 of 43 | 39 of 43 |
| MRR@10 | 0.665 | 0.665 |

The router filtered 19 of 43 questions: 18 to the right topic, 1 to a wrong one (the right passage is then hidden). The right passage moved up for 0 questions and down for 0; 0 entered the top 5 and 0 left it.

## Sensitivity to the threshold (shown for transparency, not used to choose)

| Threshold | Questions filtered | Wrong topic | In top 5 | In top 10 | MRR@10 |
|---|---|---|---|---|---|
| no router | 0 | 0 | 32 | 39 | 0.665 |
| 0.4 | 34 | 2 | 32 | 38 | 0.645 |
| 0.5 | 26 | 2 | 32 | 38 | 0.644 |
| 0.6 | 19 | 1 | 32 | 39 | 0.665 |
| 0.7 | 10 | 0 | 32 | 39 | 0.665 |
| 0.8 | 5 | 0 | 32 | 39 | 0.665 |

## Out-of-scope warnings on the unanswerable dev questions

Warnings: 3 of 13 (oos-02 [out_of_scope], oos-03 [out_of_scope], oos-04 [out_of_scope]). A warning never blocks: the language model still decides.

## Per question (threshold 0.6)

| qid | true topic | router | confidence | filtered | rank without | rank with |
|---|---|---|---|---|---|---|
| gcp-01 | gcp | gcp | 0.84 | yes | 1 | 1 |
| gcp-02 | gcp | gcp | 0.64 | yes | 1 | 1 |
| gcp-03 | gcp | gcp | 0.75 | yes | - | - |
| gcp-04 | gcp | gcp | 0.55 | no | 1 | 1 |
| gcp-05 | gcp | gcp | 0.78 | yes | 5 | 5 |
| gcp-06 | gcp | gcp | 0.42 | no | 1 | 1 |
| csv-01 | csv_di | csv_di | 0.63 | yes | 1 | 1 |
| csv-02 | csv_di | csv_di | 0.57 | no | 6 | 6 |
| csv-03 | csv_di | csv_di | 0.68 | yes | 1 | 1 |
| csv-04 | csv_di | csv_di | 0.51 | no | 4 | 4 |
| csv-05 | csv_di | pv | 0.23 | no | 2 | 2 |
| csv-06 | csv_di | csv_di | 0.42 | no | 1 | 1 |
| csv-07 | csv_di | gcp | 0.51 | no | 1 | 1 |
| csv-08 | csv_di | gcp | 0.34 | no | 7 | 7 |
| csv-09 | csv_di | csv_di | 0.55 | no | 1 | 1 |
| csv-10 | csv_di | csv_di | 0.62 | yes | 1 | 1 |
| csv-11 | csv_di | csv_di | 0.85 | yes | 1 | 1 |
| csv-12 | csv_di | csv_di | 0.84 | yes | 1 | 1 |
| pv-01 | pv | pv | 0.53 | no | 2 | 2 |
| pv-02 | pv | pv | 0.75 | yes | 6 | 6 |
| pv-03 | pv | pv | 0.63 | yes | 1 | 1 |
| pv-04 | pv | pv | 0.72 | yes | - | - |
| pv-05 | pv | pv | 0.38 | no | 1 | 1 |
| gmp-01 | gmp | gmp | 0.49 | no | 3 | 3 |
| gmp-02 | gmp | gmp | 0.89 | yes | 1 | 1 |
| gmp-03 | gmp | gmp | 0.57 | no | 7 | 7 |
| gmp-04 | gmp | out_of_scope | 0.26 | no | 6 | 6 |
| gmp-05 | gmp | gmp | 0.45 | no | 3 | 3 |
| gmp-06 | gmp | csv_di | 0.34 | no | 9 | 9 |
| sub-01 | submissions | submissions | 0.50 | no | 2 | 2 |
| sub-02 | submissions | submissions | 0.40 | no | 1 | 1 |
| sub-03 | submissions | submissions | 0.69 | yes | 1 | 1 |
| sub-04 | submissions | submissions | 0.48 | no | 1 | 1 |
| spec-01 | csv_di | csv_di | 0.49 | no | 10 | 10 |
| spec-02 | gcp | csv_di | 0.63 | yes | - | - |
| spec-03 | pv | pv | 0.73 | yes | 1 | 1 |
| spec-04 | csv_di | csv_di | 0.36 | no | 1 | 1 |
| spec-05 | csv_di | submissions | 0.33 | no | 1 | 1 |
| spec-06 | csv_di | csv_di | 0.82 | yes | 1 | 1 |
| spec-07 | gcp | csv_di | 0.36 | no | - | - |
| spec-08 | submissions | submissions | 0.67 | yes | 1 | 1 |
| spec-09 | submissions | submissions | 0.63 | yes | 1 | 1 |
| spec-10 | gmp | out_of_scope | 0.37 | no | 1 | 1 |
