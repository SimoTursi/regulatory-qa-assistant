"""Exercise 03 · Calling a language model through the Anthropic API, step by step.

Run:  .venv/bin/python exercises/03_llm_api_basics.py

Needs credentials: ANTHROPIC_API_KEY in .env (or an `ant auth login` profile). The script
makes 5 small calls to claude-haiku-5-5. At the price listed when this was written
($0.10 per million input tokens, $0.50 per million output tokens, for prompts up to 100K
tokens) the whole script costs well under one cent. Check the current price on the
Anthropic pricing page; the script prints the tokens used, so you can compute the cost.

Concepts:
- A *message* call sends a system prompt (standing instructions) and a list of messages
  (the conversation) and gets back a list of *content blocks*.
- Claude Haiku 5.5 thinks before answering (adaptive thinking, on by default). The thinking
  blocks come first and their text is empty unless requested, so read blocks by type,
  never as response.content[0].
- *Tokens* are pieces of words (roughly 3/4 of a word in English). You pay per token, for
  input and output separately; thinking counts as output.
- *Structured outputs*: the API forces the answer to follow a JSON schema, here defined
  with a Pydantic class. Our assistant uses this so that citations are machine-checkable.
"""

import os
import time

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
client = anthropic.Anthropic()  # finds ANTHROPIC_API_KEY or an `ant auth login` profile


def text_of(response) -> str:
    return "".join(block.text for block in response.content if block.type == "text")


def report(response, seconds: float) -> None:
    u = response.usage
    print(
        f"  [{response.stop_reason} · {u.input_tokens} in + {u.output_tokens} out · {seconds:.1f} s]"
    )


# --- 1. The simplest call ----------------------------------------------------------------------
t = time.perf_counter()
response = client.messages.create(
    model=MODEL,
    max_tokens=1000,  # upper limit for thinking + answer
    messages=[{"role": "user", "content": "In one sentence: what is an audit trail in GMP?"}],
)
print("1. Plain call:")
print("  block types:", [block.type for block in response.content])
print(" ", text_of(response))
report(response, time.perf_counter() - t)
# Expected: a correct-sounding sentence, from the model's general knowledge. Nothing tells
# you where it comes from: this is the "no retrieval" situation RAG is meant to fix.

# --- 2. The same question, grounded in a passage ----------------------------------------------
passage = (
    "Consideration should be given, based on a risk assessment, to building into the system "
    "the creation of a record of all GMP-relevant changes and deletions (a system generated "
    '"audit trail"). For change or deletion of GMP-relevant data the reason should be documented.'
)
t = time.perf_counter()
response = client.messages.create(
    model=MODEL,
    max_tokens=1000,
    system="Answer only from the passage. If it does not contain the answer, say so.",
    messages=[
        {
            "role": "user",
            "content": f"<passage id='P1'>{passage}</passage>\n\nWhat is an audit trail in GMP?",
        }
    ],
)
print("\n2. Grounded in a passage (EU GMP Annex 11, section 9):")
print(" ", text_of(response))
report(response, time.perf_counter() - t)
# Expected: the answer now uses the passage's wording ("record of all GMP-relevant changes
# and deletions", "based on a risk assessment") and can be checked against P1.

# --- 3. A question the passage does not cover -----------------------------------------------
t = time.perf_counter()
response = client.messages.create(
    model=MODEL,
    max_tokens=1000,
    system="Answer only from the passage. If it does not contain the answer, say so.",
    messages=[
        {
            "role": "user",
            "content": f"<passage id='P1'>{passage}</passage>\n\n"
            "How long must audit trails be retained?",
        }
    ],
)
print("\n3. Not covered by the passage:")
print(" ", text_of(response))
report(response, time.perf_counter() - t)
# Expected: the model says the passage does not specify a retention period. Watch whether it
# adds a period "from memory" anyway: that would be exactly the failure we must test for.

# --- 4. Structured output: the answer as validated JSON ---------------------------------------


class Statement(BaseModel):
    text: str
    citations: list[str]


class Answer(BaseModel):
    status: str  # "answered" or "not_covered"
    statements: list[Statement]


t = time.perf_counter()
response = client.messages.parse(
    model=MODEL,
    max_tokens=1000,
    system="Answer only from the passages. Cite passage IDs for every statement.",
    messages=[
        {
            "role": "user",
            "content": f"<passage id='P1'>{passage}</passage>\n\n"
            "When must the reason for a data change be documented?",
        }
    ],
    output_format=Answer,
)
answer = response.parsed_output  # a validated Answer object, not a string
print("\n4. Structured output:")
print("  status:", answer.status)
for st in answer.statements:
    print(f"  - {st.text}  {st.citations}")
report(response, time.perf_counter() - t)
# Expected: status "answered" and one statement citing ["P1"]. Because the output is data,
# code can check every citation: src/regqa/generate.py rejects IDs that were not retrieved.

# --- 5. Effort: how much the model thinks ------------------------------------------------------
for effort in ("low", "medium"):
    t = time.perf_counter()
    response = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        output_config={"effort": effort},
        messages=[{"role": "user", "content": "List three ALCOA+ principles, one line each."}],
    )
    print(f"\n5. effort={effort}:")
    print(" ", text_of(response).replace("\n", "\n  "))
    report(response, time.perf_counter() - t)
# Lower effort usually means fewer output tokens and a faster reply. For answering from
# passages we start with "medium" (the model's default) and can measure "low" in step 4b.

# --- Try it yourself ----------------------------------------------------------------------------
# 1. In section 3, remove "If it does not contain the answer, say so." from the system prompt.
#    Does the model now invent a retention period?
# 2. Run section 1 twice: is the wording identical? (We cannot set temperature on this model,
#    so answers vary a little between runs: we state this in the evaluation.)
# 3. Compute the cost of the whole run from the printed token counts.
