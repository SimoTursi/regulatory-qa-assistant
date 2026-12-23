# Error analysis · BM25 baseline on the dev gold set

Run: `bm25(k1=1.5,b=0.75)`, `gold_dev.csv` (33 questions, drafted by the developer from the documents),
chunker 1.2, 1,378 chunks. Metrics: hit@5 0.818, MRR@10 0.602, doc_hit@5 1.000.

**Main finding:** for all 33 questions BM25 finds the right *document* in the top 5. The 6 questions that miss
the top 5 fail on the *passage*, for three reasons.

| Question | Rank of right passage | Cause |
|---|---|---|
| gcp-03 "Who has to **keep** the essential records … and **for how long**?" | 14 | Vocabulary mismatch: the text says "retained … for the required period" |
| gmp-03 "How long must batch production records … be **kept**?" | 24 | Vocabulary mismatch: "retained for at least 1 year"; a chunk with many "batch production records" wins |
| csv-08 "… data collected with **wearables** or other digital health technologies?" | 37 | Vocabulary mismatch ("wearables", "who or what generated" vs "data originator"); the definition of DHT wins |
| pv-02 "What minimum information makes an **individual case safety report** valid?" | 19 | Acronym mismatch: the text says "ICSR" |
| pv-04 "What is an **individual case safety report** according to ICH E2D(R1)?" | 17 | Acronym mismatch; the title page (which spells out the words) wins |
| gcp-05 "What is an **estimand**?" | 6 | Definition question: the term appears in almost every chunk of E9(R1), so it does not discriminate |

**Interpretation.** Keyword search cannot match synonyms ("keep" / "retain"), paraphrases ("who generated the
data" / "data originator") or acronyms ("individual case safety report" / "ICSR"). These are the cases where
semantic search with embeddings should help; step 3b tests this.

**Possible BM25 improvements (not applied, to keep the baseline simple):** stemming, an acronym list
(ICSR, DHT, CTD, …), down-weighting title pages.

**Caveat:** the questions were written by the developer while reading the passages, which favours keyword
overlap. Results on independently written questions are expected to be lower.

## Update: 43 questions, including 10 specialist-style questions

Ten questions (`spec-01`..`spec-10`, author `claude-specialist`, pending review by Simone) were written the
way a regulatory or clinical specialist would ask them, *before* looking up the answer, so they use their own
words rather than the document's.

Run: same retriever and chunks, `gold_dev.csv` with 43 questions. Metrics: hit@1 0.419, hit@5 0.814,
MRR@10 0.584, doc_hit@5 1.000. In 35 of 43 questions the right passage was among the top 5.

| Subset | Right passage at rank 1 | Right passage in top 5 | Right document in top 5 |
|---|---|---|---|
| 33 developer-drafted questions | 15 / 33 | 27 / 33 | 33 / 33 |
| 10 specialist-style questions | 3 / 10 | 8 / 10 | 10 / 10 |

With only 10 questions this is indicative. The top-5 rate is similar, but the right passage is much less often
ranked first.

**New failure type: a document from another regulator or guideline wins.**

| Question | Rank of right passage | What ranked above it |
|---|---|---|
| spec-01 "Can we sign GMP records electronically … **in the EU**?" | 4 | FDA 21 CFR Part 11 (US) chunks; EU Annex 11 is the right source |
| spec-03 "… lack of efficacy as an ICSR?" | 2 | ICH E2D(R1) instead of EMA GVP Module VI |
| spec-04 "How often should we review audit trails …?" | 2 | FDA Part 11 guidance instead of the FDA data integrity Q&A |
| spec-06 "Who is responsible for validating an AI tool used in pharmacovigilance?" | 2 | EMA GVP Module IX (signal management) |
| spec-08 "What frequency categories … side effects in the SmPC?" | 2 | ICH M4E(R2) (clinical overview) |

BM25 treats "EU" as one more word, not as a condition on jurisdiction. Many real questions carry such an
implicit filter (region, regulator, document type). This argues for metadata filtering and the question
router (step 5), not only for semantic search.

**Missed questions (not in the top 10).**

| Question | Cause |
|---|---|
| spec-02 "Our CRO wants to do **source data verification remotely**. Is that acceptable?" | Paraphrase: the text says "remote and secure, direct read-only access to source records". A glossary chunk of E6(R3) (definitions, dense in technical terms) ranks first |
| spec-07 "Can the investigator **hand off** tasks to site staff …?" | Synonym: the text says "delegation"; a chunk on investigator sign-off in the EMA computerised-systems guideline ranks first |

**Cases to check with embeddings (step 3b):** synonyms (gcp-03, gmp-03, spec-07), paraphrases (csv-08, spec-02),
acronyms (pv-02, pv-04), wrong-regulator confusion (spec-01, spec-03, spec-04).
