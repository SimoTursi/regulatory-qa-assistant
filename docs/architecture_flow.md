# How one question flows through the assistant

This is the reference picture of the system. Every later step is described as a change to this flow: what
changes, what stays, which problems remain and which improvements are planned.

Current version: **step 6, app written** (Streamlit screen over the same flow; waiting for the first
run). Since step 5d the router can sit between live steps 1 and 2 (`--router`,
optional). On the gold dev set it did not change retrieval, so the filter stays off: the router is used
as a **topic label and out-of-scope warning** (decision 2026-12-23), shown in the app and logged.

**Where we are**

| 1 Requirements | 2 Documents | 3 Retrieval | 4 Answers | 5 Router | 6 App | 7 Validation | 8 Proposal |
|---|---|---|---|---|---|---|---|
| ✅ | ✅ | ✅ | ✅ | ✅ | 🔶 written | ⏳ | ⏳ |

There are two flows:
- **A. Live flow**: what happens when a user asks a question (CLI today, app in step 6).
- **B. Evaluation flow** (offline): how we measure the live flow on the dev questions, including the
  LLM judge. It never changes an answer shown to a user.

## Actors

| Actor | What it is | Where it runs |
|---|---|---|
| **User** | A regulatory affairs or clinical operations specialist | — |
| **Our code** | Orchestrates the steps and checks the language model (`src/regqa/ask.py` or the app `app/streamlit_app.py` + `app_logic.py`, `generate.py`, `audit.py`) | Local machine |
| **Retrieval** | BM25 keyword search + `bge-small-en-v1.5` embeddings, fused with Reciprocal Rank Fusion (`retrieve.py`) | Local machine |
| **LLM** | Claude Haiku 5.5 through the Anthropic API, behind a swappable interface | Anthropic servers |
| **Evaluator** (offline) | Asks the dev questions automatically and scores the answers (`evaluate_answers.py`) | Local machine |
| **Judge** (offline) | Claude Haiku 5.5 with a separate prompt, checking each statement against its cited passages (`judge.py`) | Anthropic servers |
| **Reviewer** (offline) | Simone, labelling a random sample of statements by hand to check the judge | — |

## A. Live flow

```mermaid
sequenceDiagram
    actor U as User
    participant C as Our code
    participant R as Retrieval (BM25 + embeddings)
    participant L as LLM (Claude Haiku 5.5)
    U->>C: 1. Question (free text)
    C->>R: 2. Question
    R->>R: 3. Score all 1,378 chunks, fuse the two rankings
    R-->>C: Top 5 chunks with metadata
    C->>C: 4. Build prompt: rules v1.1 + passages P1..P5 + question
    C->>L: 5. Prompt (about 4,000 tokens) + JSON schema
    L-->>C: JSON: status, statements with citations, gaps
    C->>C: 6. Validate: citations real? every statement cited? status consistent?
    C->>C: 7. Render: P-IDs to document/section/page, gaps as warnings
    C->>C: 8. Append one line to the audit log
    C-->>U: 9. Answer + warnings + 5 passages + PDF links + disclaimer
    U->>U: 10. Read the source and decide
```

### Step by step: input, reasoning, output

| # | Who | Input | What it does and how it "reasons" | Output |
|---|---|---|---|---|
| 1 | User | A need: "can we sign GMP records electronically in the EU?" | Phrases the question in their own words (not the document's) | Question text |
| 2 | Our code | Question text | Without `--router`: passes it unchanged. With `--router` (step 5d): the embeddings router predicts a topic; if its confidence is ≥ 0.6, retrieval may only return that topic's documents; "out of scope" with confidence ≥ 0.6 only adds a warning | Question text (+ allowed documents, warning) |
| 3 | Retrieval | Question + 1,378 chunks (embeddings cached on disk) | **BM25** scores chunks by shared words, weighting rare words more. **bge-small** turns the question into a 384-number vector (with the BGE query instruction) and compares it with every chunk vector by cosine similarity. **RRF** merges the two rankings using only positions: 1/(60 + rank) from each. No understanding of meaning beyond word overlap and topic similarity; no notion of EU vs US | The 5 best chunks with document, section, pages, score, rank |
| 4 | Our code | Question + 5 chunks | Numbers the chunks P1..P5 (short IDs are copied more reliably than long chunk IDs); wraps each in a `<passage>` tag with its metadata; adds the fixed system prompt v1.1 (6 rules: use only the passages, cite every statement, decline if not covered, put what is missing in "gaps", stay close to the wording, do not decide) | System prompt + user prompt (passages + question) |
| 5 | LLM | The prompt and the JSON schema; it sees only the 5 passages, not the other chunks, the links or the scores | Thinks first (hidden, but billed). Decides whether the passages answer the question; picks the relevant sentences and rewrites them as short statements close to the passage; attaches the passage IDs; lists what the passages do not cover | JSON: `status` (answered / not_covered), `statements` [text + citations], `gaps` [text] |
| 6 | Our code | JSON + the list of valid IDs P1..P5 | Deterministic checks, no trust in the model: an ID that was not retrieved, a statement without a citation, "not_covered" with statements, or "answered" with none blocks the answer | Status kept, or `invalid`; validation details |
| 7 | Our code | Validated JSON + chunk metadata + `data/sources.csv` | Replaces each P-ID with short document name, section and pages; shows gaps as "Not covered by the retrieved passages"; turns `not_covered` into the fixed sentence; turns `invalid`/`error` into "no reliable answer" | Readable answer |
| 8 | Our code | Everything above | Appends one JSON line (never rewrites): question, chunks with document hashes, model, settings, prompt version and hash, raw answer, validation, tokens, latency, git commit, context tag | Audit log entry |
| 9 | Our code → User | Readable answer + passages | Prints the answer, then the 5 passages (start of the text + PDF link) and the disclaimer | What the user sees |
| 10 | User | Answer + sources | Opens the PDF, checks the statements against the original text, decides | The decision (always human) |

Each actor checks the previous one: retrieval selects, the LLM judges what was selected, our code checks
the LLM, the user checks everything against the source.

### What each actor sees

| | Retrieval | LLM | User |
|---|---|---|---|
| Question | Yes | Yes | Yes |
| Documents | All 1,378 chunks | Only the 5 retrieved passages, full text | Start of the 5 passages + PDF links |
| Rules (system prompt) | No | Yes | No |
| What it understands | Shared words, similar topic; not jurisdiction, not negation | Meaning: does the passage answer the question? | Everything; makes the decision |
| Output | Ranking of chunks | JSON with status, citations, gaps (+ hidden reasoning) | The decision |

## B. Evaluation flow (offline)

```mermaid
sequenceDiagram
    participant E as Evaluator
    participant A as Live flow (steps 2-8)
    participant J as Judge (Haiku, separate prompt)
    actor S as Reviewer (Simone)
    E->>A: E1. Each dev question (43 answerable + 13 unanswerable), 3 times
    A-->>E: Answers + audit log entries tagged with the run id
    E->>E: E2. Score: outcome class, gold cited?, consistency, cost
    E->>E: E3. Baseline: same model, no retrieval (skips steps 2-3)
    E->>J: J1. Each answered question (repeat 1): statements + cited passages + gold evidence
    J-->>E: Verdict per statement + answer vs gold
    E->>S: J2. 20 random statements, without the judge's verdicts
    S-->>E: Manual verdicts
    E->>E: J3. Agreement judge vs reviewer
```

| # | Who | Input | What it does and how it "reasons" | Output |
|---|---|---|---|---|
| E1 | Evaluator | `gold_dev.csv`, `unanswerable_dev.csv` | Runs retrieval once per question (it is deterministic), then calls the LLM 3 times on the same passages, because the model has no temperature setting and answers can change | 168 answers, each logged with `run_id`, `qid`, `repeat` |
| E2 | Evaluator | Answers + gold evidence quote | Code only, no model. Is the gold passage among the 5? Did a citation point to it? Classifies each run: answered and cited the gold passage / answered from other passages / declined although the gold passage was there (LLM miss) / declined because it was not retrieved (retrieval miss) / correct refusal / answered an unanswerable question | `reports/answers/answers_dev_p<version>.*` |
| E3 | Evaluator | Questions only | Same model and output format, no passages: answers from memory | Baseline answers, 0 verifiable citations by construction |
| J1 | Judge | Question, the statements, the full text of the passages they cite (only those), the gold evidence quote | Checks the **meaning**, which our code cannot: is each statement stated in or directly implied by its cited passages (supported), partly (stronger wording, dropped condition, added detail), or not at all? Then: does the whole answer contain the gold information? Strict rule: when in doubt, the lower verdict. It never sees the generation rules | `judge_p<version>.*`: verdict + reason per statement, answer vs gold |
| J2 | Reviewer | 20 random statements (seed 42) with their cited passages, **without** the judge's verdicts (blind, so the judge cannot influence the reviewer) | Simone labels each statement with the same three verdicts | `data/eval/manual_review_faithfulness_p<version>.csv` |
| J3 | Evaluator | Judge verdicts + manual verdicts | Share of statements where they agree, confusion table, list of disagreements | `judge_p<version>_agreement.json` |

**Why a judge at all:** step 6 checks the form (the citation exists), not the content. A statement can cite
a real passage and still say more than the passage. That is the subtlest kind of hallucination.
**Why this judge:** Haiku was chosen for cost. It is the model that wrote the answers, so it may be lenient
with its own wording. Its figures are an upper bound until J3 measures agreement with the human review.

## Evolution log

One row per step: what changed in the flow and the result in plain words. Numbers only from runs
actually made; the details are in the linked report.

| Step | Change to the flow | Result in plain words | Details |
|---|---|---|---|
| 3 · retrieval | Live steps 2–3 built: BM25, embeddings, hybrid (default) | Right passage in the top 5 for 32 of 43 questions, in the top 10 for 39. Weak on synonyms and on EU vs US | [report](../reports/retrieval/retrieval_comparison.md) |
| 4a · generation | Live steps 4–9 built: prompt, JSON answer, citation checks, audit log, CLI | Works end to end. The same question can get a different status across runs (no temperature setting) | — |
| 4b · evaluation | Offline flow E1–E3 built | 0 invented citations in 168 answers. Every wrong refusal came after a retrieval miss. With retrieval 97% of unanswerable questions are declined, without it 38% | [report](../reports/answers/answers_dev_p1.1.md) |
| 4b · prompt v1.1 | Live step 4: a separate "gaps" list for what the passages do not cover | Blocked answers 6 → 0; questions with the same status in all repeats 49 → 54 of 56 | [report](../reports/answers/answers_dev_p1.1.md) |
| 4b · judge | Offline steps J1–J3 built | 169 of 199 statements supported, 30 partly, 0 not. Same model as the writer, so an upper bound; the human check (J2) is left for step 7 | [report](../reports/answers/judge_p1.1.md) |
| 4c · local LLM | Live step 5 can use a local model (Ollama) instead of Haiku, via `LLM_BACKEND` | Hook only: not run or evaluated on the 8 GB laptop | — |
| 5a · router data | Offline: 547 labelled questions (Haiku writes them from chunks; 60 out-of-scope written by hand) | About 100 per topic. Questions copy fewer words from the passage than the gold set (0.45 vs 0.67), so the test is not too easy | [report](../reports/router/dataset_report.md) |
| 5b · router TF-IDF | Offline: word counts + logistic regression, tested on documents never seen | 369 of 547 right (macro-F1 0.68; guessing gives 0.11). Flags 24 valid questions as out of scope | [report](../reports/router/router_tfidf_logreg.md) |
| 5c · router embeddings | Offline: sentence embeddings + logistic regression, same test | 397 of 547 right (0.74) and only 6 valid questions flagged out of scope. But 37 of 47 gold questions right vs 42 with TF-IDF (those often name a document or regulator) | [report](../reports/router/router_comparison.md) |
| 5c · combined router | Offline: average of the two routers' probabilities | 395 of 547 (embeddings 397), 39 of 47 gold questions (37), 11 valid questions flagged out of scope (6). Rule fixed before the run not met: **embeddings router chosen for 5d** | [report](../reports/router/router_comparison.md) |
| 5d · router in the flow | Live step 2: confident router (≥ 0.6, fixed from cross-validation) limits search to one topic; out of scope = warning only | No change: right passage in the top 5 for 32 of 43 with or without it. 19 questions filtered (18 right topic, 1 wrong, already a miss); the misses are inside the right topic (wrong document of the same topic), so a topic filter cannot fix them. Out-of-scope warning on 3 of 4 off-topic questions, 0 on the 43 valid ones | [report](../reports/router/routing_retrieval.md) |

| 6 · app | Live steps 1 and 9 on one page: life-science areas covered, example questions, question box, topic label and off-topic warning, cited answer next to the passages ("open PDF at this page"), Useful / Not useful feedback in `logs/feedback.jsonl` linked to the audit entry; GitHub link | *To fill after the first run (`make app`)* | — |

## Planned changes to the flow

| Step | Where in the flow | Change |
|---|---|---|
| 7 | Evaluation flow J2–J3 | Human check of the judge; final test on questions written by Simone |
