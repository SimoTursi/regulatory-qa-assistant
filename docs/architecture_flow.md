# How one question flows through the assistant

This is the reference picture of the system. Every later step is described as a change to this flow: what
changes, what stays, which problems remain and which improvements are planned.

Current version: **step 4b** (prompt v1.1 with a separate gaps list; answer evaluation on the dev set).

## Actors

| Actor | What it is | Where it runs |
|---|---|---|
| **User** | A regulatory affairs or clinical operations specialist | — |
| **Our code** | Orchestrates the steps and checks the language model (`src/regqa/ask.py`, `generate.py`, `audit.py`) | Local machine |
| **Retrieval** | BM25 keyword search + `bge-small-en-v1.5` embeddings, fused with Reciprocal Rank Fusion (`retrieve.py`) | Local machine |
| **LLM** | Claude Haiku 5.5 through the Anthropic API, behind a swappable interface | Anthropic servers |

## Flow

```mermaid
sequenceDiagram
    actor U as User
    participant C as Our code
    participant R as Retrieval (BM25 + embeddings)
    participant L as LLM (Claude Haiku 5.5)
    U->>C: 1. Question
    C->>R: 2. Question
    R->>R: 3. Score all 1,378 chunks
    R-->>C: Top 5 chunks
    C->>C: 4. Number them P1..P5, add rules and question
    C->>L: 5. Prompt (about 4,000 tokens)
    L-->>C: JSON: status + statements citing P1..P5
    C->>C: 6. Validate citations (invented? uncited? inconsistent?)
    C->>C: 7. Resolve P-IDs to document, section, page
    C->>C: 8. Append audit log entry
    C-->>U: 9. Answer + 5 passages + links to the PDFs
    U->>U: 10. Verify in the source and decide
```

1. The **user** asks a question.
2. **Our code** passes it to retrieval.
3. **Retrieval** scores all chunks (shared words and similar meaning) and returns the 5 best.
4. **Our code** builds the prompt: fixed rules (system prompt), the 5 passages numbered P1..P5 with
   their metadata, the question.
5. The **LLM** reads only those 5 passages and returns structured JSON: `answered` with statements and
   citations, or `not_covered`.
6. **Our code validates** the answer. An invented citation, an uncited statement or an inconsistent
   status blocks the answer.
7. **Our code resolves** P-IDs to short document names, sections and pages. `not_covered` becomes the
   fixed sentence "The provided documents do not cover this."
8. **Our code logs** everything to `logs/audit.jsonl`: question, chunks, model, prompt hash, raw answer,
   validation result, tokens, latency, git commit.
9. The **user** receives the answer, the passages and the links.
10. The **user** verifies and decides. The assistant never decides.

Each actor checks the previous one: retrieval selects, the LLM judges what was selected, our code checks
the LLM, the user checks everything against the source.

## What each actor sees

| | Retrieval | LLM | User |
|---|---|---|---|
| Question | Yes | Yes | Yes |
| Documents | All 1,378 chunks | Only the 5 retrieved passages, full text | Start of the 5 passages + PDF links |
| Rules (system prompt) | No | Yes | No |
| What it understands | Shared words, similar topic; not jurisdiction, not negation | Meaning: does the passage answer the question? | Everything; makes the decision |
| Output | Ranking of chunks | JSON with status and citations (+ hidden reasoning) | The decision |

## Evolution log

Each step records its effect on the flow. Numbers only from runs actually made.

| Step | What changes in the flow | What stays | Problems found | Improvements planned |
|---|---|---|---|---|
| 3 · retrieval | Steps 2–3 built: BM25, embeddings, hybrid (default) | — | Synonyms and acronyms (BM25); topic dilution in multi-section chunks (embeddings); no notion of jurisdiction. Hybrid on 43 dev questions: right passage in top 5 for 32, in top 10 for 39 | Reranker, smaller chunks, metadata filter, router |
| 4a · generation | Steps 4–9 built: prompt v1.0, structured output, code-side validation, audit log, CLI | Retrieval as in step 3 | "Can we sign GMP records electronically in the EU?": EU Annex 11 section 14 not retrieved, so the answer can only use FDA or say "not covered"; the same input gave `answered` once and `not_covered` twice (no temperature setting on this model) | Measure in 4b: citation correctness, faithfulness, refusals, repeated runs, no-retrieval baseline |
| 4b · answer evaluation (part 1) | No change to the flow; an automatic "user" asks 43 answerable + 13 unanswerable dev questions, 3 times each, plus a baseline that skips steps 2-3 | Prompt v1.0, hybrid retriever, k = 5 | 0 invented citations in 168 runs. The LLM never declined when the gold passage was retrieved; all 9 wrong refusals came after a retrieval miss (step 3). 6 runs blocked because the prompt asks to state what is *not* covered (rule 3) while every statement must cite a passage (rule 2): a conflict in our prompt, step 4. Same status in all 3 repeats for 49 of 56 questions. Without retrieval the same model answered 7 of 13 unanswerable questions from memory, with no verifiable source | Prompt v1.1 with a separate uncited "gaps" field; faithfulness judge (part 2); fix retrieval misses (spec-01, spec-02, pv-04, gmp-04) |
| 4b · prompt v1.1 | Step 4: prompt rules and output schema get a separate "gaps" list (what the passages do not cover, no citation); step 7 shows gaps as warnings | Retrieval, validation rules, audit log | Same 168 dev runs: 0 blocked answers (v1.0: 6), same status in all repeats for 54 of 56 questions (v1.0: 49), answered with the gold citation 96 of 129 (v1.0: 94). Wrong refusals after a retrieval miss rose from 9 to 13 (gmp-03 and spec-01 now always declined). The model adds at least one gap to 89 of 117 answers, some of them trivial | Faithfulness judge (part 2); ask for material gaps only; fix retrieval misses |

## Planned changes to the flow

| Step | Where in the flow | Change |
|---|---|---|
| 4b | After step 9 | Evaluation of answers on the gold set (no change to the flow itself) |
| 4c | Step 5 | Local LLM (Ollama) as an alternative actor: data stays on the machine |
| 5 | Between steps 1 and 2 | New actor: question router (topic label, out-of-scope flag, retrieval filter) |
| 6 | Steps 1 and 9 | Streamlit app replaces the CLI; feedback buttons added to the log |
