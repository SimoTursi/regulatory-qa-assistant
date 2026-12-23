# 01 · Customer problem and stakeholders

> **Scenario, not a real customer.** This is a realistic scenario written to frame the prototype.
> No real company, person or confidential data is involved.

## 1. Problem statement

A mid-sized pharmaceutical company runs clinical trials in the EU and the US and markets several products.
Its Regulatory Affairs (RA) and Clinical Operations teams answer many questions every week such as
*"What does ICH E6 say about sponsor oversight of delegated trial activities?"* or
*"Does Annex 11 require an audit trail for changes to GMP-relevant data?"*.

Today the answer is found by opening PDF guidelines from EMA, FDA, ICH and the European Commission,
searching them by hand and copying the relevant passage into an email or a document. This is:

- **slow**: a specialist may spend from minutes to hours on one question, depending on how many documents are involved;
- **inconsistent**: different people may find different passages, or an outdated version of a guideline;
- **hard to trace**: the reasoning behind an answer is often not recorded with the exact source and version.

**Question for the prototype:** can an assistant answer such questions quickly, **always citing the exact
source passage** (document, section, page), and say *"The provided documents do not cover this"* when the
evidence is missing?

## 2. Stakeholders

| Stakeholder | Role in the scenario | What they need | What changes for them |
|---|---|---|---|
| Regulatory affairs specialist (primary user) | Answers regulatory questions, prepares submissions | Fast, cited answers they can verify | Starts from a cited answer and a link to the source instead of searching PDFs |
| Clinical operations specialist (primary user) | Runs trials, applies GCP in practice | Clear answers on GCP and trial systems | Same as above, focused on GCP and clinical systems |
| QA / validation lead | Owns computerised-system validation and data integrity | Traceability, audit log, known limits, test evidence | Can review how the tool was tested and what it logs |
| Head of Regulatory (sponsor) | Decides whether to invest in a pilot | Evidence of benefit and risk, rough effort | Gets a proposal backed by measured results |
| IT / data protection | Hosts and secures the tool | Where data goes, which external services are called | Can choose the API variant or the local-model variant |

## 3. Scope of the prototype

- **In scope:** a curated set of about 20 public guidance documents (EMA, FDA, ICH, European Commission) covering
  GCP, computerised systems and data integrity, pharmacovigilance, GMP, and submissions and labelling.
  Questions in English. Answers with citations, retrieved passages shown, refusal when not covered, audit log.
- **Out of scope:** confidential company documents, legal or regulatory advice, automatic decisions,
  keeping the document set up to date automatically, languages other than English.

## 4. Assumptions

| ID | Assumption | Consequence if wrong |
|---|---|---|
| A-01 | Users can verify an answer quickly if the exact passage is shown next to it | Showing passages would not save time; the user interface would need rethinking |
| A-02 | A small curated document set is enough to show value | Coverage gaps would make the assistant refuse too often |
| A-03 | Public documents only, so a hosted LLM API is acceptable | A real customer may require the local-model variant (data stays on site) |
| A-04 | Users ask mostly factual "what does the guideline say" questions | Interpretive or strategic questions would get weaker answers and should be refused |
| A-05 | The gold test set, written by the developer from the documents, is representative enough to compare designs | Results are indicative only; real user questions are needed in a pilot |

## 5. Success criteria (targets set before any measurement)

These are **targets**, decided in advance, not results. Measured values will be reported in `04_validation.md`.

| Criterion | Target | Plain-language version |
|---|---|---|
| Retrieval hit@5 on the gold set | ≥ 0.80 | In at least 8 of 10 questions, the right source passage is among the top 5 shown |
| Citation correctness | ≥ 95% of citations point to a passage that supports the claim | Almost every citation can be checked and holds up |
| Hallucinated citations | 0 on the test set | The assistant never cites a passage that does not exist |
| Correct refusal on out-of-scope questions | ≥ 90% | It declines at least 9 of 10 questions it cannot answer |
| Response time (API variant) | Median < 10 s | An answer arrives in seconds, not minutes |

## 6. Human in the loop

The assistant supports human review and **never decides on its own**. The specialist reads the answer, checks
the cited passages, and makes the decision. The tool is not legal or regulatory advice.
