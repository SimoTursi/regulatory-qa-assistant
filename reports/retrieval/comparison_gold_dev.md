# Retrieval comparison · gold_dev.csv (43 questions)

| Retriever | hit@1 | hit@3 | hit@5 | hit@10 | mrr@10 | doc_hit@5 | right passage in top 5 |
|---|---|---|---|---|---|---|---|
| bm25(k1=1.5,b=0.75) | 0.419 | 0.721 | 0.814 | 0.837 | 0.584 | 1.000 | 35 of 43 |
| embeddings(BAAI/bge-small-en-v1.5) | 0.442 | 0.628 | 0.721 | 0.791 | 0.553 | 0.930 | 31 of 43 |
| hybrid_rrf(k=60: bm25(k1=1.5,b=0.75) + embeddings(BAAI/bge-small-en-v1.5)) | 0.581 | 0.698 | 0.744 | 0.907 | 0.665 | 0.977 | 32 of 43 |

<!-- figures:start -->

![hit@k by retriever](figures/retrieval_hit_at_k.png)

![rank of the right passage](figures/retrieval_rank_buckets.png)

<!-- figures:end -->

Rank of the first relevant chunk per question (empty = not in the top 10):

| qid | bm25 | embeddings | hybrid | question |
|---|---|---|---|---|
| gcp-01 | 1 | 1 | 1 | When must informed consent be obtained from a clinical trial participant? |
| gcp-02 | 1 | 1 | 1 | If a sponsor outsources trial activities to a CRO, who keeps the responsibility for them? |
| gcp-03 |  |  |  | Who has to keep the essential records of a clinical trial, and for how long? |
| gcp-04 | 1 | 1 | 1 | What are critical to quality factors in a clinical study? |
| gcp-05 | 6 | 8 | 5 | What is an estimand in a clinical trial? |
| gcp-06 | 1 | 1 | 1 | What does FDA mean by centralized monitoring of a clinical investigation? |
| csv-01 | 1 | 5 | 1 | Does EU GMP Annex 11 expect a system to keep a record of who changed or deleted GMP data? |
| csv-02 | 5 |  | 6 | How should a company confirm over time that its computerised systems are still validated? |
| csv-03 | 1 | 1 | 1 | Why is it a problem if several lab analysts use the same login on a CGMP computer system? |
| csv-04 | 4 | 4 | 4 | How does FDA define an audit trail in its data integrity guidance? |
| csv-05 | 2 |  | 2 | Which Part 11 requirements does FDA not intend to enforce while it re-examines the rule? |
| csv-06 | 1 | 1 | 1 | Does Part 11 apply to computer systems that were already running before 1997? |
| csv-07 | 2 | 4 | 1 | Do clinical trial systems need an audit trail for every change to electronic data? |
| csv-08 |  | 1 | 7 | How should sponsors identify who or what generated data collected with wearables or other digital health technologies? |
| csv-09 | 1 | 3 | 1 | What general approach does EMA recommend for developing and deploying AI in the medicines lifecycle? |
| csv-10 | 2 | 1 | 1 | Why are large language models a particular privacy concern according to EMA? |
| csv-11 | 2 | 2 | 1 | What framework does FDA propose to establish the credibility of an AI model? |
| csv-12 | 1 | 1 | 1 | Can generative AI or LLMs be used in critical GMP applications under the draft Annex 22? |
| pv-01 | 4 | 1 | 2 | What are the deadlines for submitting serious and non-serious ICSRs in the EU? |
| pv-02 |  | 8 | 6 | What minimum information makes an individual case safety report valid in the EU? |
| pv-03 | 1 | 1 | 1 | Which criteria make an adverse drug reaction serious? |
| pv-04 |  |  |  | What is an individual case safety report according to ICH E2D(R1)? |
| pv-05 | 2 | 1 | 1 | Which activities make up the EU signal management process? |
| gmp-01 | 3 | 2 | 3 | What does ICH Q9(R1) say about subjectivity in quality risk management? |
| gmp-02 | 1 | 1 | 1 | What are the two basic principles of quality risk management? |
| gmp-03 |  | 5 | 7 | How long must batch production records for an API be kept? |
| gmp-04 | 3 |  | 6 | Where should the retest date of an API be shown? |
| gmp-05 | 2 | 3 | 3 | What are the elements of the pharmaceutical quality system described in ICH Q10? |
| gmp-06 | 1 |  | 9 | Which data should be defined as raw data under EU GMP documentation rules? |
| sub-01 | 3 | 2 | 2 | How is the Common Technical Document structured? |
| sub-02 | 1 | 2 | 1 | What is the purpose of the Clinical Overview in a marketing application? |
| sub-03 | 1 | 1 | 1 | How should the dosing frequency be written in the SmPC? |
| sub-04 | 1 | 8 | 1 | Should prescribing information include a long list of adverse events unlikely to be caused by the drug? |
| spec-01 | 4 |  | 10 | Can we sign GMP records electronically instead of by hand in the EU? |
| spec-02 |  |  |  | Our CRO wants to do source data verification remotely. Is that acceptable? |
| spec-03 | 2 | 1 | 1 | Do we have to report a case of lack of efficacy as an ICSR? |
| spec-04 | 2 | 1 | 1 | How often should we review audit trails in our QC lab systems? |
| spec-05 | 1 | 1 | 1 | Can we keep only printouts of chromatography data instead of the electronic original? |
| spec-06 | 2 | 3 | 1 | Who is responsible for validating an AI tool used in pharmacovigilance? |
| spec-07 |  |  |  | Can the investigator hand off tasks to site staff, and what must be documented? |
| spec-08 | 2 | 2 | 1 | What frequency categories should be used for side effects in the SmPC? |
| spec-09 | 1 | 1 | 1 | Does the boxed warning have to appear in Highlights too, or only in the full prescribing information? |
| spec-10 | 1 | 1 | 1 | Can our contract manufacturer subcontract the work to another company without telling us? |
