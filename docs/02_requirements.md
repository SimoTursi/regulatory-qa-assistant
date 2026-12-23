# 02 · Requirements

Priority uses **MoSCoW**: **M**ust, **S**hould, **C**ould, **W**on't (this version).
Each requirement has a test; results will be recorded in the traceability matrix in `04_validation.md`.

## Functional requirements

| ID | Requirement | Priority | How it will be tested |
|---|---|---|---|
| FR-01 | The user can type a question in English and receive an answer | M | End-to-end test: CLI and app return an answer for gold questions |
| FR-02 | Every factual claim in an answer cites document + section and/or page | M | Automatic check of citation format on all gold answers; manual review of a sample |
| FR-03 | Citations refer only to passages that were actually retrieved for that question | M | Automatic check: every cited chunk ID is in the retrieved set (no invented citations) |
| FR-04 | When the retrieved passages do not support an answer, the assistant replies "The provided documents do not cover this" | M | Out-of-scope and unanswerable questions in the gold set; refusal rate measured |
| FR-05 | The retrieved passages are shown next to the answer, with a link to the source document | M | App review; UI test that passages and URLs are displayed |
| FR-06 | Each question is labelled with a topic (GCP, computerised systems and data integrity, pharmacovigilance, GMP, submissions and labelling, out-of-scope) | S | Router evaluation: macro-F1 and confusion matrix on a held-out set split by document |
| FR-07 | Questions labelled out-of-scope are flagged to the user | S | Gold out-of-scope questions; flag rate measured |
| FR-08 | The user can give feedback (useful / not useful) on an answer | S | App test: feedback is saved to the log |
| FR-09 | Retrieval can be filtered by topic or document | C | Unit test on the filter; retrieval metrics with and without filter |
| FR-10 | The generation model can be switched between a hosted API and a local model without code changes | S | Run the same questions with both backends via configuration |
| FR-11 | Multi-turn conversation, document upload by the user, automatic document updates | W | Not in this version |

## Non-functional requirements

| ID | Category | Requirement | Priority | How it will be tested |
|---|---|---|---|---|
| NFR-01 | Accuracy | Retrieval hit@5 ≥ 0.80 on the gold set; citation correctness ≥ 95% | M | Evaluation scripts on the gold set (validation set during development, test set once at the end) |
| NFR-02 | Traceability | Every answer is logged with question, retrieved chunk IDs, model name and version, prompt version, timestamp | M | Unit test on the audit log; inspection of log entries |
| NFR-03 | Traceability | Every source document has a manifest entry: URL, download date, version, SHA-256 hash | M | Script check: hashes in the manifest match the files |
| NFR-04 | Reproducibility | Each evaluation run records git commit, seeds and library versions; `make all` reproduces the pipeline (except API non-determinism) | M | Inspect run metadata; rerun and compare retrieval metrics |
| NFR-05 | Auditability | Logs are append-only and human-readable (one JSON line per answer) | S | Inspection; test that writing never overwrites earlier entries |
| NFR-06 | Data privacy | Only public documents are used; no personal data; API keys only in `.env`, never in Git | M | Review of `.gitignore` and repository; secret scan before publishing |
| NFR-07 | Data privacy | A local-model option exists so no data leaves the machine | S | Run with the local backend and no network calls to the API |
| NFR-08 | Response time | Median answer time < 10 s with the API backend | S | Timing recorded during the evaluation run |
| NFR-09 | Resource use | Runs on a laptop with 8 GB RAM, no GPU | M | Development hardware; peak memory noted during indexing |
| NFR-10 | Transparency | The app and README state that the tool supports human review, is not regulatory advice and may be out of date | M | Review of app text and README |
| NFR-11 | Cost | API spend for development and evaluation stays within a set monthly limit | S | Spend limit set in the provider console; token usage logged |

## Out of scope (this version)

Confidential documents, regulatory or legal advice, GxP validation of the tool itself, user accounts and access
control, non-English documents.
