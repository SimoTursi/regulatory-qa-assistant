# How one question flows through the assistant

This is the reference picture of the system. Every later step is described as a change to this flow: what
changes, what stays, which problems remain and which improvements are planned.

Current version: **step 4b** (prompt v1.1 with a separate gaps list; answer evaluation on the dev set;
faithfulness judge).

There are two flows:
- **A. Live flow**: what happens when a user asks a question (CLI today, app in step 6).
- **B. Evaluation flow** (offline): how we measure the live flow on the dev questions, including the
  LLM judge. It never changes an answer shown to a user.

## Actors

| Actor | What it is | Where it runs |
|---|---|---|
| **User** | A regulatory affairs or clinical operations specialist | — |
| **Our code** | Orchestrates the steps and checks the language model (`src/regqa/ask.py`, `generate.py`, `audit.py`) | Local machine |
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
| 2 | Our code | Question text | Passes it unchanged to retrieval; nothing is filtered yet (the router comes in step 5 of the plan) | Question text |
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

Each step records its effect on the flow. Numbers only from runs actually made.

| Step | What changes in the flow | What stays | Problems found | Improvements planned |
|---|---|---|---|---|
| 3 · retrieval | Steps 2–3 built: BM25, embeddings, hybrid (default) | — | Synonyms and acronyms (BM25); topic dilution in multi-section chunks (embeddings); no notion of jurisdiction. Hybrid on 43 dev questions: right passage in top 5 for 32, in top 10 for 39 | Reranker, smaller chunks, metadata filter, router |
| 4a · generation | Steps 4–9 built: prompt v1.0, structured output, code-side validation, audit log, CLI | Retrieval as in step 3 | "Can we sign GMP records electronically in the EU?": EU Annex 11 section 14 not retrieved, so the answer can only use FDA or say "not covered"; the same input gave `answered` once and `not_covered` twice (no temperature setting on this model) | Measure in 4b: citation correctness, faithfulness, refusals, repeated runs, no-retrieval baseline |
| 4b · answer evaluation (part 1) | Evaluation flow E1–E3 built; live flow unchanged | Prompt v1.0, hybrid retriever, k = 5 | 0 invented citations in 168 runs. The LLM never declined when the gold passage was retrieved; all 9 wrong refusals came after a retrieval miss (step 3). 6 runs blocked because the prompt asks to state what is *not* covered (rule 3) while every statement must cite a passage (rule 2): a conflict in our prompt, step 4. Same status in all 3 repeats for 49 of 56 questions. Without retrieval the same model answered 7 of 13 unanswerable questions from memory, with no verifiable source | Prompt v1.1 with a separate uncited "gaps" field; faithfulness judge (part 2); fix retrieval misses (spec-01, spec-02, pv-04, gmp-04) |
| 4b · prompt v1.1 | Step 4: prompt rules and output schema get a separate "gaps" list (what the passages do not cover, no citation); step 7 shows gaps as warnings | Retrieval, validation rules, audit log | Same 168 dev runs: 0 blocked answers (v1.0: 6), same status in all repeats for 54 of 56 questions (v1.0: 49), answered with the gold citation 96 of 129 (v1.0: 94). Wrong refusals after a retrieval miss rose from 9 to 13 (gmp-03 and spec-01 now always declined). The model adds at least one gap to 89 of 117 answers, some of them trivial | Faithfulness judge (part 2); ask for material gaps only; fix retrieval misses |
| 4b · judge (part 2) | Evaluation flow J1–J3 built; live flow unchanged | Everything in flow A | Haiku judge on repeat 1 of run 20261223T165046Z: 39 answers, 199 statements, 169 supported, 30 partially supported, 0 not supported; every statement supported in 19 of 39 answers. Same model as the writer, so an upper bound. Human review (J2) deliberately left empty for now: the sample file and `make judge-agreement` are ready, so at validation time it can be measured how often the judge and the human reviewer agree | Fill J2 and run J3 during validation (step 7) |
| 4c · local backend (hook only) | Live step 5: the LLM actor can be Haiku (API, default) or a local model served by Ollama, chosen with `LLM_BACKEND` in `.env`. Same prompt, schema, validation and audit log; the log records which backend answered | Everything else in flow A | Not run or evaluated here: a 3B model needs about 2–3 GB of free RAM and is slow on the 8 GB development laptop. Small local models are expected to break the schema and citation rules more often; the code turns that into a logged error, never a hidden answer | Evaluate on a machine with enough memory, with the same `make eval-answers` |

## Planned changes to the flow

| Step | Where in the flow | Change |
|---|---|---|
| 5 | Between live steps 1 and 2 | New actor: question router (topic label, out-of-scope flag, retrieval filter) |
| 6 | Live steps 1 and 9 | Streamlit app replaces the CLI; feedback buttons added to the log |
