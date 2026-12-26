# Regulatory Q&A assistant for life sciences

A tool that answers questions about pharmaceutical regulations, using only official guidelines and showing the
exact source of every statement.

![The app: a question, the answer with its sources, and the decision of the user](docs/app_demo.gif)

## 1. The problem

Before a medicine reaches patients, a company must follow rules on clinical trials, manufacturing, safety and
documentation. The rules are published as long PDF guidelines by several authorities:

- **EMA**, the European Medicines Agency, and the **European Commission**, for the European Union;
- **FDA**, the Food and Drug Administration, for the United States;
- **ICH**, an international council that writes guidelines shared by many countries.

A specialist who needs one answer has to find the right document and the right paragraph. A general chatbot is
faster, but it answers from memory: it can be wrong, and it can invent a source.

**The question of this project:** can an assistant answer quickly, always show where the answer comes from, and
say so when the documents do not contain it?

## 2. The solution

1. The user writes a question.
2. The tool finds the 5 most relevant passages in 24 official guidelines.
3. A language model writes the answer using only those 5 passages, and cites one for every statement.
4. The code checks that every citation is real. If one is not, the answer is blocked.
5. The user reads the answer next to its sources and decides whether to accept it.

This method is called **retrieval-augmented generation (RAG)**: first retrieve the evidence, then generate the
answer. The tool supports a person and never decides on its own. Every step is explained in
[How it works](docs/how_it_works.md).

![Flow: from 24 guidelines to an answer that a person checks](docs/flow.svg)

## 3. The data

| | |
|---|---|
| Documents | 24 public guidelines, 788 pages |
| Areas | Clinical trials, computerised systems, drug safety, manufacturing, submissions |
| Passages | 1,378, of 300 words at most, each with its document, section and page |

### The 24 documents

These documents are the only input of the tool. They were chosen to cover five areas of the work of a regulatory or clinical
team, with at least four documents each.

**Clinical trials (GCP, good clinical practice)**: how to plan and run studies on people, protecting them and the data. 4 documents.

| Document | Issued by | What it covers |
|---|---|---|
| [ICH E6(R3)](https://ich.org/guidelines/e6/) | ICH | How to run a clinical trial: duties of sponsors and investigators, consent, monitoring, records |
| [ICH E8(R1)](https://ich.org/guidelines/e8/) | ICH | How to plan good clinical studies and choose what matters most for their quality |
| [ICH E9(R1)](https://ich.org/guidelines/e9-r1/) | ICH | How to define exactly which treatment effect a trial measures (the estimand) |
| [FDA Risk-Based Monitoring Q&A](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/risk-based-approach-monitoring-clinical-investigations-questions-and-answers) | FDA | How to focus the monitoring of a trial on its main risks |

**Computerised systems and data integrity**: how to keep computer systems, electronic records and AI reliable and traceable. 8 documents.

| Document | Issued by | What it covers |
|---|---|---|
| [EU GMP Annex 11](https://health.ec.europa.eu/medicinal-products/eudralex/eudralex-volume-4_en) | European Commission | Rules for computer systems used in medicine manufacturing: validation, security, audit trail |
| [FDA Part 11 Guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/part-11-electronic-records-electronic-signatures-scope-and-application) | FDA | When US rules on electronic records and electronic signatures apply |
| [FDA Data Integrity Q&A](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/data-integrity-and-compliance-drug-cgmp-questions-and-answers) | FDA | How to keep manufacturing data complete, reliable and traceable |
| [EMA Computerised Systems in Clinical Trials](https://www.ema.europa.eu/en/human-regulatory-overview/research-development/compliance-research-development/good-clinical-practice/good-clinical-practice-inspectors-working-group) | EMA | Rules for computer systems and electronic data in clinical trials |
| [FDA Electronic Systems in Clinical Investigations Q&A](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/electronic-systems-electronic-records-and-electronic-signatures-clinical-investigations-questions) | FDA | Electronic systems, records and signatures in clinical trials, for the US |
| [EMA AI Reflection Paper](https://www.ema.europa.eu/en/use-artificial-intelligence-ai-medicinal-product-lifecycle-scientific-guideline) | EMA | How the EMA sees the use of AI, from medicine discovery to use after approval |
| [FDA AI Regulatory Decision-Making (draft)](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/considerations-use-artificial-intelligence-support-regulatory-decision-making-drug-and-biological) | FDA | How to show that an AI model is credible when its results support a regulatory decision |
| [EU GMP Annex 22 (draft)](https://health.ec.europa.eu/consultations/stakeholders-consultation-eudralex-volume-4-good-manufacturing-practice-guidelines-chapter-4-annex_en) | European Commission | Proposed rules for AI models used in medicine manufacturing |

**Pharmacovigilance (drug safety)**: how to collect, report and assess the side effects of medicines. 4 documents.

| Document | Issued by | What it covers |
|---|---|---|
| [ICH E2A](https://ich.org/guidelines/e2a/) | ICH | Which side effects seen in clinical trials must be reported quickly, and by when |
| [ICH E2D(R1)](https://ich.org/guidelines/e2d-r1/) | ICH | How to manage and report single safety cases after a medicine is approved |
| [EMA GVP Module VI](https://www.ema.europa.eu/en/human-regulatory-overview/post-authorisation/pharmacovigilance-post-authorisation/good-pharmacovigilance-practices-gvp) | EMA | How to collect, manage and submit reports of suspected side effects in the EU |
| [EMA GVP Module IX](https://www.ema.europa.eu/en/human-regulatory-overview/post-authorisation/pharmacovigilance-post-authorisation/good-pharmacovigilance-practices-gvp) | EMA | How to detect and assess new safety signals |

**Manufacturing (GMP, good manufacturing practice)**: how to make medicines with constant quality. 4 documents.

| Document | Issued by | What it covers |
|---|---|---|
| [ICH Q9(R1)](https://ich.org/guidelines/q9/) | ICH | How to assess and control risks to the quality of a medicine |
| [ICH Q10](https://ich.org/guidelines/q10/) | ICH | How to organise a company's quality system over the life of a product |
| [ICH Q7](https://ich.org/guidelines/q7/) | ICH | Good manufacturing practice for active ingredients |
| [EU GMP Chapter 4](https://health.ec.europa.eu/medicinal-products/eudralex/eudralex-volume-4_en) | European Commission | Which manufacturing documents are needed, how to write them and how long to keep them |

**Submissions and labelling**: how to request approval and write the official product information. 4 documents.

| Document | Issued by | What it covers |
|---|---|---|
| [ICH M4(R4)](https://ich.org/guidelines/m4/) | ICH | How to organise the dossier used to request approval (the Common Technical Document) |
| [ICH M4E(R2)](https://ich.org/guidelines/m4e/) | ICH | How to present the clinical part of that dossier |
| [EC SmPC Guideline](https://health.ec.europa.eu/medicinal-products/eudralex/eudralex-volume-2_en) | European Commission | How to write the EU product information for healthcare professionals |
| [FDA PLR Labeling Guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/labeling-human-prescription-drug-and-biological-products-implementing-plr-content-and-format) | FDA | How to write and format the US prescribing information |

Full titles, versions and dates are in [data/sources.csv](data/sources.csv).

### What the data shows

![Share of questions with the right passage found, by topic](reports/figures/data_search_by_topic.png)

Two facts from the [data overview](reports/data_overview.md):

- **The library is not balanced.** 6 of the 24 documents contain more than half of the passages.
- **The search is weakest on drug safety**, where it finds the right passage for 27 of 40 questions. This is the first
  place to look for improvements.

## 4. The results

| Question | Result | How it was measured |
|---|---|---|
| Does the search find the right passage? | **252 of 291 (87%)** | Final test: questions never used during development, run once. Target: 80% |
| Does it invent sources? | **0 in 168 answers** | The code compares every citation with the passages found |
| Does it admit when the documents have no answer? | **38 of 39 (97%)** | 13 questions without an answer, asked 3 times. The same model without the documents: 38% |
| How long does an answer take? | **1.9 seconds** | Median of 168 answers |

![Final test of the search](reports/figures/search_final_test.png)

The final test uses questions generated by a language model. On 43 questions prepared separately, the
search finds the right passage for 32 (74%), below the target. The search is therefore the part to improve first.

Full reports: [final test](reports/search_final_test.md) ·
[search in development](reports/search_development.md) · [answers](reports/answers.md) ·
[data quality](reports/data_quality.md)

## 5. The skills behind it

| Skill | What was done | Code |
|---|---|---|
| **Data analysis** | Described the documents and the search errors with SQL queries and charts | [data_overview.py](src/regqa/measure/data_overview.py) |
| **Data preparation** | Turned PDFs into a clean table and checked its quality | [chunk.py](src/regqa/prepare/chunk.py) |
| **NLP** (natural language processing) | Built a search that combines exact words and meaning, and compared it with each one alone | [retrieve.py](src/regqa/answer/retrieve.py) |
| **AI** | Connected a language model that answers only from the evidence, with automatic citation checks | [generate.py](src/regqa/answer/generate.py) |
| **Data science** | Set a target, compared every part with a simpler alternative, kept a final test aside | [evaluate.py](src/regqa/measure/evaluate.py) |

Tools: Python, pandas, SQL (SQLite), sentence-transformers, Anthropic API, Streamlit, matplotlib, pytest,
Git.

## 6. How to use the app

The app has three pages: **Ask a question** (the tool), **Documents** (the 24 guidelines) and **How to use** (these
instructions, and how to read an answer).

1. **Ask.** The page works like a chat: write a question in English and press Enter, or click one of the
   three examples, one for each kind of answer. Say whether you mean the EU or the US. Each question is separate: the
   assistant does not remember the previous ones.
2. **Read the answer.** Each statement ends with its document, section and page. If the guidelines do not cover the
   question, the app says so.
3. **Check the sources.** The passages are next to the answer: click one to read it and to open the original PDF.
4. **Decide.** Confirm the answer, mark it for correction or reject it, and enter your initials. The decision is
   saved.

Do not enter confidential information: the question is sent to an external AI service.

## 7. The limits

- **No regulatory specialist has checked the answers.** The code proves that a source exists, not that the statement
  says exactly the same thing. An early automatic check marked 30 of 199 statements as only partly supported by
  their source. The user must always read the source.
- **The tool sometimes misses an answer that exists.** In 13 of 129 answers (43 questions, asked 3 times) it said "not
  covered" although the guidelines contain the answer, because the search had not found the right passage.
- **The questions do not come from real users.** They were prepared with the help of a language model, so the results
  are an indication, not proof.
- **Only the search has a final test.** The written answers were measured on the questions used during development, so
  those results may be slightly optimistic.
- **The guidelines are a copy from 23 December 2026.** They are not updated automatically. Two of them are drafts.
- **Tables and diagrams lose their layout** when the text is extracted from the PDFs.

This is not legal or regulatory advice.

## 8. How to install it

You need Python 3.11, about 1 GB of free memory and an Anthropic API key (a paid service: one answer costs a small
fraction of a cent).

```bash
make install          # 1. create the environment and install the packages
cp .env.example .env  # 2. then write your API key in the .env file
make ingest           # 3. download the guidelines (the 6 FDA files must be saved by hand, see docs/data_sources.md)
make chunk            # 4. extract the text and split it into passages
make embed            # 5. prepare the search by meaning
make app              # 6. open the app on http://localhost:8501
```

`make help` lists the other commands, `make test` runs the automated tests.

## 9. What is in each folder

| Folder | Content |
|---|---|
| `app/` | The three pages the user sees |
| `src/regqa/prepare/` | Part 1: from the PDFs to a searchable library |
| `src/regqa/answer/` | Part 2: from a question to a cited answer and a recorded decision |
| `src/regqa/measure/` | Part 3: the evaluation and its charts |
| `data/` | The list of documents and the questions used for the tests |
| `docs/` | [How it works](docs/how_it_works.md), step by step, and the [sources with their reuse terms](docs/data_sources.md) |
| `reports/` | The results, one page each. `figures/` has the charts, `details/` the raw results |
| `tests/` | The automated tests |

## 10. Sources

© European Medicines Agency. © European Union, licensed under CC BY 4.0. © International Council for Harmonisation
(ICH). FDA content is in the public domain. The PDFs are not in this repository, and none of these organisations
endorses the project. Details: [data sources](docs/data_sources.md).
