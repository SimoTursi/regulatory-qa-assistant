# How it works, step by step

The project has three parts: **prepare** the documents once, **answer** each question, and **measure** the result.

![Flow: the guidelines become passages and an index. For each question the tool finds 5 passages, writes the answer and checks the citations. If they are real the user sees the answer and decides, otherwise the answer is blocked.](flow.svg)

## Part 1. Prepare the documents

The code of this part is in [`src/regqa/prepare/`](../src/regqa/prepare/).

### Step 1. Download the guidelines

- **What happens:** the code downloads the 24 PDFs from the official websites. The [README](../README.md#the-24-documents)
  says what each one covers; the full list is in [`data/sources.csv`](../data/sources.csv). For each file it records the address, the date and a **hash**, a code computed from the content.
- **Why:** if a file changes, its hash changes. We can always prove which version produced an answer.
- **Code:** [`ingest.py`](../src/regqa/prepare/ingest.py)

### Step 2. Split the text into passages

- **What happens:** the code extracts the text, removes page headers and page numbers, and splits it by section. Each
  passage has 300 words at most. When a long section is split, 50 words are repeated between neighbours, so that a
  sentence is not separated from its context.
- **Why:** a whole guideline is too long to be a useful source. A passage is short enough to be read and checked.
- **Result:** a table with 1,378 rows. Each row has the text, document, section, page and web address. 93% of the
  passages have a section number.
- **Code:** [`chunk.py`](../src/regqa/prepare/chunk.py). Checks: [data quality report](../reports/data_quality.md)

### Step 3. Turn each passage into numbers

- **What happens:** a small model (`bge-small-en-v1.5`), running on the computer, turns each passage into a list of 384
  numbers called an **embedding**. Texts with a similar meaning get similar numbers.
- **Why:** the search can then find a passage that uses different words from the question.
- **Code:** [`embed.py`](../src/regqa/prepare/embed.py)

## Part 2. Answer a question

The code of this part is in [`src/regqa/answer/`](../src/regqa/answer/).

### Step 4. Find the 5 best passages

Two searches run on all the passages:

1. **By words (BM25).** A passage scores higher if it contains the words of the question, above all the rare ones. It is good
   with exact terms such as "Annex 11".
2. **By meaning (embeddings).** A passage scores higher if its numbers are close to those of the question. It can connect "keep
   records" with "records should be retained".

Each search makes a ranking. The two are merged with **Reciprocal Rank Fusion**: a passage gets 1 / (60 + position) points from
each ranking, and the points are added. A passage that is high in both rankings comes out on top. The first 5 go to
the next step.

- **Why both:** each one misses passages that the other finds. Part 3 shows that the combination works better.
- **Code:** [`retrieve.py`](../src/regqa/answer/retrieve.py)

### Step 5. Write the answer

- **What happens:** the 5 passages, numbered P1 to P5, are sent with the question to a **language model**, a program that
  writes text (Claude Haiku, through the Anthropic API). The instructions are strict:
  - use only the passages, not your own knowledge;
  - cite at least one passage for every statement;
  - if the passages do not contain the answer, say that it is not covered;
  - do not take the final decision.
- **Result:** not free text but a fixed structure: a list of statements, each with its citations, and a list of what
  is missing.
- **Code:** [`generate.py`](../src/regqa/answer/generate.py)

### Step 6. Check the citations

- **What happens:** ordinary code, not AI, checks that each cited passage is one of the 5 that were sent, and that no
  statement is without a citation. If a check fails, the answer is not shown.
- **Why:** a language model can make mistakes even with clear instructions.
- **What it does not check:** whether the statement says exactly what the passage says. That is up to the user.
- **Code:** the function `validate` in [`generate.py`](../src/regqa/answer/generate.py)

### Step 7. Save a record

- **What happens:** the question, the passages, the answer, the model, the version of the instructions and the time are
  added to a log file. Existing lines are never changed.
- **Why:** in regulated work it must be possible to reconstruct later how an answer was produced.
- **Code:** [`audit.py`](../src/regqa/answer/audit.py)

### Step 8. The user decides

- **What happens:** the app is a chat. It shows the answer and, next to it, the sources. Each question is separate: the
  previous ones are not sent to the language model. The user confirms the answer, marks it for correction
  or rejects it, with initials and a note. The decision goes into a second log, linked to the answer. A changed
  decision is added as a new line.
- **What it is not:** the app has no login, so the initials are not an electronic signature.
- **Code:** [`ask.py`](../app/app_pages/ask.py) (screen), [`app_logic.py`](../src/regqa/answer/app_logic.py) (logic)

## Part 3. Measure the result

The code of this part is in [`src/regqa/measure/`](../src/regqa/measure/).

### The questions

| Group | Number | Used for |
|---|---|---|
| Curated questions, with the exact sentence that answers them | 43 | Search and answers, during development |
| Questions without an answer in the documents | 13 | Checking that the tool admits it |
| Generated questions, each written by a language model from one passage | 196 | Search, during development |
| Generated questions kept aside | 291 | Final test of the search, run once |

The final test is separate because a system adjusted on some questions tends to look better on those same questions. The two
questions written from the same passage are always in the same group.

### The search

**Measure:** for how many questions is the right passage among the first 5 results?

| Questions | By words | Combined search (in the app) |
|---|---|---|
| Final test (291) | 226 (78%) | **252 (87%)** |
| Generated, development (196) | 144 (73%) | **157 (80%)** |
| Curated, development (43) | **35 (81%)** | 32 (74%) |

The combined search is better on both large groups. On the 43 curated questions the search by words finds 3 more, a
difference too small to be reliable.

Code: [`evaluate.py`](../src/regqa/measure/evaluate.py)

### The answers

The 43 curated questions and the 13 without an answer were asked 3 times each, because a language model can answer
differently each time. That gives 168 answers.

- **Invented citations:** 0.
- **Questions without an answer, correctly declined:** 38 of 39. The same model without the documents: 38%.
- **When the right passage was among the 5, the answer cited it every time.** The errors start in the search, not in the
  writing.

Code: [`evaluate_answers.py`](../src/regqa/measure/evaluate_answers.py)
