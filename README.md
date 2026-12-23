# Regulatory Q&A Assistant for Life Sciences

An assistant for regulatory affairs and clinical operations teams in pharma and biotech. It answers questions
from **24 public EMA, European Commission, FDA and ICH guidelines**, cites the exact passage behind every
statement, and says *"The provided documents do not cover this"* when the guidelines do not contain the answer.

> **It supports human review and never decides on its own.** It is not legal or regulatory advice, and the
> documents are a dated snapshot. A specialist always reads the cited source before acting.

<p align="center">
  <img src="reports/readme/app_demo.gif" width="90%" alt="Demo of the app: the landing page, a question about generative AI under draft EU GMP Annex 22 typed and asked, then the cited answer next to the guideline passages to verify">
</p>

**Contents:** [Business answer](#the-business-question-and-the-answer-so-far) ·
[Skills](#skills-demonstrated) · [How it works](#how-a-question-flows-through-the-system) ·
[Consulting path](#from-customer-problem-to-prototype) · [Results](#results-by-component) ·
[Quality](#quality-and-traceability-gxp-inspired) · [Limits](#limits-stated-plainly) · [Run it](#how-to-run)

**Status:** prototype. Steps 1 to 6 are built and measured on a development question set. Steps 7–8 are still
to do: validation against a held-out test set, the proposal and the system card.
All numbers below come from runs that were actually made; the linked reports give the details.

---

## The business question, and the answer so far

> People in pharma regulatory and clinical teams lose hours searching EMA, FDA and ICH guidelines.
> **Can an assistant answer regulatory questions quickly, always citing the exact source passage, and say
> "I don't know" when the documents don't cover it?**

| The business wants… | Measured on the development set | In plain words |
|---|---|---|
| **Quick answers** | Median **1.9 s** per answer (90th percentile 3.6 s) | Seconds, instead of opening and searching PDFs by hand |
| **Every claim cited, never invented** | **0 invented citations** and **0 uncited statements** in 168 answers. When the right passage was retrieved, the answer cited it **every time** | Every sentence points to a real passage that the reader can open |
| **Faithful to the source** | **169 of 199** statements fully supported by their cited passage, 30 partly, **0 unsupported** (automatic judge, an upper bound until the human review) | The text says what the guideline says |
| **"I don't know" when it should** | **38 of 39** unanswerable questions declined (97%). The same model **without** the documents declined only 38% | Grounding in the documents is what makes it honest |
| **Find the right passage** | Right passage among the 5 given to the model for **32 of 43** questions (74%), among the top 10 for **39 of 43** | The weak link: the requirement target was 80% for the top 5 |

**Verdict so far:** citation discipline and honest refusals hold up well. The bottleneck is **search**: when the
right passage is not retrieved, the assistant either declines (13 of 129 answers) or answers from other,
related passages (20 of 129). It never invents a source, so a missed search becomes a missing answer, not a
wrong citation. The next improvement is in retrieval (re-ranking, a larger k), not in the language model.

<p>
  <img src="reports/readme/honesty.gif" width="49%" alt="Animation: unanswerable questions declined, 97% with the guidelines versus 38% for the same model without them">
  <img src="reports/readme/answers.gif" width="49%" alt="Animation: of 129 answerable runs, 96 cite the right passage, 20 answer from other passages, 13 decline after a search miss">
</p>


---

## Skills demonstrated

Built end to end, the way a data scientist would deliver it to a client: define the
decision, build a baseline, measure, analyse errors, and report honestly.

**Data science and machine learning**
- Supervised text classification: TF-IDF and sentence embeddings with logistic regression, compared with a
  majority-class floor ([`router.py`](src/regqa/router.py))
- Leakage-free evaluation: cross-validation grouped by source document, near-duplicate checks, evaluation
  questions excluded from training, a held-out test set reserved for one final run
- Metrics chosen for the decision: hit@k and MRR for search, macro-F1 and confusion matrices for the router,
  refusal rate, faithfulness and consistency for answers, each paired with a plain-language version
- Baselines for every component: keywords before embeddings, TF-IDF before embeddings, no retrieval before RAG
- Error analysis and decisions from evidence: why search misses, and an idea (topic filtering) measured and
  rejected ([report](reports/router/routing_retrieval.md))
- Synthetic training data with quality controls: lexical-overlap and near-duplicate checks, filters against
  shortcuts ([`router_data.py`](src/regqa/router_data.py))
- Reproducibility: fixed seeds, pinned versions, git commit and input hashes in every report

**NLP and LLM engineering**
- Retrieval-augmented generation with hybrid search (BM25 + embeddings, Reciprocal Rank Fusion)
  ([`retrieve.py`](src/regqa/retrieve.py))
- Structured output, versioned prompts and citation validation in code ([`generate.py`](src/regqa/generate.py))
- Evaluating LLM systems: repeated runs for non-determinism, LLM-as-judge with a blind human sample, cost and
  latency tracking ([`evaluate_answers.py`](src/regqa/evaluate_answers.py), [`judge.py`](src/regqa/judge.py))
- Swappable model backends: a hosted API and a local model behind the same interface

**Data engineering and software**
- Python, pandas, NumPy, scikit-learn, sentence-transformers, rank-bm25, pypdf, matplotlib, Streamlit,
  Anthropic API
- PDF ingestion with provenance (URL, date, SHA-256) and section-aware chunking
  ([`ingest.py`](src/regqa/ingest.py), [`chunk.py`](src/regqa/chunk.py))
- 196 automated tests (pytest), linting and formatting (ruff), one-command pipeline (Make), git
- Data visualisation: every report figure and every GIF here is generated by code from saved results
  ([`readme_gifs.py`](src/regqa/readme_gifs.py))

**Consulting and the regulated domain**
- From customer problem to requirements with IDs and tests ([01](docs/01_problem_and_stakeholders.md),
  [02](docs/02_requirements.md)), process and architecture mapping ([flow](docs/architecture_flow.md))
- GxP-inspired traceability: audit trail, document manifest, human-in-the-loop design
- Writing for non-technical readers: every metric comes with a sentence anyone can read

---

## How a question flows through the system

<p align="center">
  <img src="reports/readme/how_it_works.gif" width="85%" alt="Animation: one real question goes through the topic router, hybrid search, the language model and the code check, and comes out as an answer citing EU GMP Annex 22">
</p>

```mermaid
flowchart LR
    U([Regulatory specialist]) -->|question in own words| R[Topic router<br/>embeddings + logistic regression]
    R -->|topic label,<br/>off-topic warning| S[Hybrid search<br/>BM25 + bge-small, RRF]
    S -->|top 5 passages<br/>with document, section, page| L[Claude Haiku<br/>answers only from the passages]
    L -->|statements + passage IDs| V{Code check<br/>citations real?<br/>every claim cited?}
    V -->|valid| A[Answer with citations<br/>+ the 5 passages + PDF links]
    V -->|invalid| B[Blocked: no answer shown]
    A --> U
    V -.->|every answer| G[(Append-only<br/>audit log)]
```

1. **Topic router.** A small ML model labels the question (clinical trials/GCP, computerised systems and data
   integrity, pharmacovigilance, GMP, submissions and labelling) and warns when it looks off-topic.
2. **Hybrid search.** Keyword search (BM25) and semantic search (`bge-small-en-v1.5` embeddings) each rank the
   1,378 passages; Reciprocal Rank Fusion merges the two rankings.
3. **Generation.** The language model receives only the 5 passages and must cite a passage ID for every
   statement, or answer "not covered". It returns structured JSON, not free text.
4. **Validation in code.** Citations to passages that were not retrieved, uncited statements or an inconsistent
   status block the answer. The model is checked, not trusted.
5. **Audit log.** Question, retrieved passage IDs, document hashes, model, prompt version, answer, validation
   and timestamp go to an append-only log.

The full reference picture, step by step (input, reasoning, output), plus the evaluation flow and a log of how
each step changed the flow: [`docs/architecture_flow.md`](docs/architecture_flow.md).

---

## From customer problem to prototype

Run as a small consulting engagement: problem → requirements → prototype → validation → proposal.

| Deliverable | Status |
|---|---|
| [01 · Customer problem and stakeholders](docs/01_problem_and_stakeholders.md) (a realistic scenario, not a real customer) | ✅ |
| [02 · Requirements](docs/02_requirements.md): functional and non-functional, each with an ID, priority and test | ✅ |
| [Data sources and reuse terms](docs/data_sources.md) | ✅ |
| [Architecture and flow](docs/architecture_flow.md) | ✅ |
| 03 · Process map (as-is / to-be) | step 7 |
| 04 · Validation and test plan with traceability matrix | step 7 |
| 05 · One-page customer proposal | step 8 |
| 06 · System card | step 8 |

### Requirements check (development set; final check on the test set in step 7)

| Requirement | Target | Result | Status |
|---|---|---|---|
| FR-03 Citations only to retrieved passages | no invented citations | 0 in 168 answers | ✅ met |
| FR-04 "Not covered" when evidence is missing | refuse unanswerable questions | 97% (38 of 39) | ✅ met |
| FR-05 Passages and source links shown next to the answer | in the app | shown, PDF opens at the cited page | ✅ met |
| FR-06 Topic label | macro-F1 on unseen documents | 0.735 (guessing: 0.107) | ✅ built |
| FR-07 Off-topic questions flagged | flag rate | 51 of 60 in cross-validation; 0 false warnings on the 43 dev questions | ✅ built |
| FR-08 User feedback saved | logged | linked to the audit entry, tested | ✅ met |
| NFR-01 Retrieval accuracy | hit@5 ≥ 0.80 | **0.744** | ❌ not met |
| NFR-02 / NFR-05 Traceable, append-only log | every answer logged | yes, tested | ✅ met |
| NFR-03 Document manifest with hashes | every document | 24 of 24 | ✅ met |
| NFR-07 Local model option | runs offline | interface built (Ollama), not run on the 8 GB laptop | ⏳ not evaluated |
| NFR-08 Response time | median < 10 s | 1.9 s | ✅ met |

---

## Results by component

Each component was compared with a simple baseline, and the simplest option that works was kept.

### 1. Documents ([data quality report](reports/data_quality.md))

24 documents, 788 pages, split into **1,378 passages** by section heading (300 words at most, 50 words of
overlap). 93% of the passages carry a detected section number, so citations can name the section and not only
the page. Each passage keeps its document, section, pages and source URL.

### 2. Search: keywords vs embeddings vs hybrid ([report](reports/retrieval/retrieval_comparison.md))

| On 43 dev questions | BM25 (keywords) | Embeddings | **Hybrid (kept)** |
|---|---|---|---|
| Right passage ranked 1st | 18 | 19 | **25** |
| In the top 5 | **35** | 31 | 32 |
| In the top 10 | 36 | 34 | **39** |
| MRR@10 | 0.584 | 0.553 | **0.665** |

<img src="reports/readme/search.gif" width="80%" alt="Animation: share of questions with the right passage in the top k, for keyword, embedding and hybrid search">

Hybrid search puts the right passage first most often and finds the most within 10. Keywords alone are slightly
better at exactly 5, which is why a re-ranker or k = 7 is the next thing to try. The main failure modes are
written up in the [error analysis](reports/retrieval/bm25_error_analysis.md), for example a US document beating
the EU one on the same topic.

### 3. Answers with citations ([report](reports/answers/answers_dev_p1.1.md), [judge](reports/answers/judge_p1.1.md))

56 questions (43 answerable, 13 unanswerable: off-topic, not in the documents, or asking for a decision),
each asked **3 times** because API answers are not fully deterministic.

- Prompt v1.0 → v1.1 (a separate list for what the passages do not cover): blocked answers **6 → 0**, questions
  with the same status in all three repeats **49 → 54 of 56**.
- Cost of one full evaluation run (168 answers): about **$0.13** at the prices assumed in the report.

<p>
  <img src="reports/answers/figures/answers_prompt_versions.png" width="49%" alt="Prompt v1.0 versus v1.1">
  <img src="reports/answers/figures/judge_verdicts_p1.1.png" width="49%" alt="Judge verdicts per statement">
</p>

The judge is the same model family as the writer, so its figures are an upper bound. A blind sample of 20
statements is reserved for a human check in step 7.

### 4. Topic router ([comparison](reports/router/router_comparison.md), [dataset](reports/router/dataset_report.md))

547 labelled questions: about 100 per topic, generated from passages and filtered for leakage, plus 60
off-topic questions written by hand. The router is scored with **cross-validation grouped by document**: it is
always tested on guidelines it never saw in training.

| | TF-IDF + logistic regression | **Embeddings + logistic regression (kept)** | Average of both |
|---|---|---|---|
| Right topic, unseen documents | 369 of 547 (macro-F1 0.676) | **397 of 547 (0.735)** | 395 of 547 (0.726) |
| Valid questions wrongly flagged off-topic | 24 of 487 | **6 of 487** | 11 of 487 |
| Dev questions (different style) | 42 of 47 | 37 of 47 | 39 of 47 |

<img src="reports/readme/router.gif" width="80%" alt="Animation: router macro-F1 on unseen guidelines, majority floor 0.107, TF-IDF 0.676, average 0.726, embeddings 0.735">

**Does the router improve search?** No. Limiting the search to the predicted topic changed nothing on the dev
set (32 of 43 in the top 5 with or without it), because the misses happen *inside* the right topic
([report](reports/router/routing_retrieval.md)). So the router is used as a **topic label and off-topic
warning**, and the filter stays off. An idea that was measured and not adopted.

<img src="reports/router/figures/routing_retrieval_hits.png" width="70%" alt="Right passage found without and with the router">

### 5. The app

A single-page Streamlit app: example questions, the answer next to the passages to verify, a "open the PDF at
this page" button for each source, the topic label, an off-topic warning, and useful / not useful feedback
saved next to the audit entry. Code: [`app/streamlit_app.py`](app/streamlit_app.py).

---

## Quality and traceability (GxP-inspired)

The project follows practices inspired by GxP and ALCOA+ (attributable, legible, contemporaneous, original,
accurate). It does **not** claim GxP compliance.

- **Every answer is traceable:** an append-only audit log records question, retrieved passage IDs and document
  hashes, model and backend, prompt version and hash, answer, validation result, tokens, latency, git commit and
  UTC timestamp. No credential is ever logged.
- **Every document is identified:** [`data/raw/manifest.csv`](data/raw/manifest.csv) holds URL, download date,
  version, status (final/draft) and SHA-256 hash for each of the 24 PDFs.
- **Every evaluation run is reproducible:** reports record git commit, seeds, library versions and input-file
  hashes. Library versions are pinned and seeds fixed. API answers are not fully deterministic, which is why
  each question is asked three times and consistency is reported.
- **The model is checked by code:** invented or missing citations block the answer before it is shown.
- **Human in the loop:** the user sees the passages and the source link and decides. A human review of the
  automatic judge is part of step 7.

---

## Limits, stated plainly

- **Small, self-made development set.** 43 answerable and 13 unanswerable questions, drafted for development and
  still pending the author's review. The results are indicative, not proof. A held-out test set written by the
  author will be used **once**, at the end.
- **Search misses 11 of 43 dev questions** in the top 5, below the 80% target.
- **Not up to date by itself.** The guidelines are a snapshot downloaded on 2026-12-23; two documents are drafts
  (EU GMP Annex 22, FDA AI guidance) and are labelled as such.
- **The judge is not independent** of the writer. Its results are an upper bound until the human check.
- **PDF extraction limits:** tables and diagrams lose structure (for example the CTD diagrams in ICH M4).
- **The local model** (data stays on the machine) is implemented but not evaluated on the 8 GB development laptop.

---

## How to run

Requirements: Python 3.11, about 1 GB of free RAM (CPU only, no GPU), and an Anthropic API key for answers.

```bash
make install                 # create .venv and install pinned dependencies
cp .env.example .env         # add ANTHROPIC_API_KEY (or use `ant auth login`)
make test                    # 196 tests, no API calls

make ingest                  # download the guidelines (FDA PDFs: save by hand, see docs/data_sources.md)
make chunk                   # extract text and split into passages
make embed                   # compute passage embeddings once (cached)

make app                     # open the app on http://localhost:8501
make ask Q="Can we sign GMP records electronically in the EU?"   # or one question in the terminal
```

Re-run the evaluations (each writes a report with figures under `reports/`):

```bash
make eval-retrieval          # search: BM25 vs embeddings vs hybrid (no API)
make eval-answers            # answers on the dev set, 3 repeats + no-retrieval baseline (API, about $0.13)
make judge                   # faithfulness judge (API)
make router-eval             # router comparison (no API)
make router-routing          # search with vs without the router (no API)
make figures                 # redraw every figure and README GIF from saved results
```

## Repository layout

```
app/            Streamlit app
src/regqa/      pipeline: ingest, chunk, embed, retrieve, generate, router, evaluate, judge, audit
data/           sources list, manifest, evaluation and router question sets (PDFs not versioned)
docs/           consulting deliverables and the architecture flow
reports/        evaluation reports with figures
exercises/      worked exercises for the tools used
tests/          pytest suite
```

## Sources and reuse terms

Only public documents are used, and no personal data. The PDFs are not committed: the repository holds the
download script and the manifest. Terms checked on 2026-12-23 ([details](docs/data_sources.md)):

- **EMA:** © European Medicines Agency; reproduction allowed with acknowledgement of the source.
- **European Commission (EudraLex):** © European Union, licensed under CC BY 4.0.
- **FDA:** U.S. Food and Drug Administration content, public domain.
- **ICH:** © International Council for Harmonisation; use allowed with acknowledgement of ICH copyright.

No endorsement by any of these organisations is implied.
