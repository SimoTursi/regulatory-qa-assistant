"""Generate a cited answer from retrieved passages, then check the citations in code.

Flow for one question:
1. the retrieved chunks are numbered P1..Pk and put in the prompt with their metadata;
2. the language model must return structured JSON (schema `ModelAnswer`): either
   "answered" with a list of statements, each citing passage IDs, or "not_covered";
3. our code validates the result (`validate`): every citation must be one of the passages
   actually shown (FR-03), every statement must cite at least one (FR-02), and a
   "not_covered" answer must have no statements (FR-04). The model is never trusted on this.

The model sits behind a small interface (`LLMBackend`) so it can be swapped: the Anthropic
API (default) or a local Ollama model (optional, LLM_BACKEND=ollama; FR-10, NFR-07). Tests use
a fake backend.
"""

from __future__ import annotations

import csv
import hashlib
import os
import time
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Literal, Protocol

import pandas as pd
from pydantic import BaseModel, Field

# 1.0: first version.
# 1.1: things the passages do not cover go in a separate "gaps" list without citations. In 1.0,
#      rule 3 asked for such a sentence as a statement while rule 2 required a citation for every
#      statement, so 6 of 168 dev runs were blocked by validation (reports/answers, run 20261223T162907Z).
PROMPT_VERSION = "1.1"
SOURCES_CSV = Path(__file__).resolve().parents[2] / "data" / "sources.csv"
NOT_COVERED = "The provided documents do not cover this."
DISCLAIMER = (
    "This assistant supports human review. It is not regulatory or legal advice, and the "
    "documents may be out of date: verify the cited passages before acting."
)

SYSTEM_PROMPT = f"""You answer questions from regulatory affairs and clinical operations \
specialists in the pharmaceutical industry, using only the passages provided with each question. \
The passages come from public EMA, FDA, ICH and European Commission guidance documents.

Rules:
1. Use only the information in the passages. Do not use outside knowledge, even if you are sure \
it is correct, because the user must be able to verify every statement in the cited passage.
2. Split the answer into short statements. Each statement must cite the ID(s) of the passage(s) \
that support it, such as ["P2"] or ["P1", "P4"]. Cite only IDs that appear in the passages.
3. If the passages do not contain the information needed to answer, set status to "not_covered" \
and return no statements. Do this also when the passages are only loosely related, or when the \
question asks for something the documents cannot answer (for example legal advice or a decision \
about a specific product). A partial answer is acceptable only if every statement is supported.
4. Put what the passages do not cover in the "gaps" list, one short sentence each, without \
citations (for example "The passages do not give a retention period in years."). Never put such \
sentences in the statements. Leave gaps empty if the answer is complete or status is not_covered.
5. Keep the wording close to the passage. Do not add numbers, deadlines or conditions that are \
not in the passage. Mention which document a requirement comes from when documents differ \
(for example EU versus US).
6. Do not give the final decision: the specialist decides. The app shows this notice to the user: \
"{DISCLAIMER}"
"""


# --- Structured output schema (what the model must return) ---------------------------------
class Statement(BaseModel):
    text: str = Field(description="One claim, supported by the cited passages")
    citations: list[str] = Field(description='Passage IDs supporting the claim, e.g. ["P2"]')


class ModelAnswer(BaseModel):
    status: Literal["answered", "not_covered"]
    # Required (no default): structured outputs work most reliably when every field is required.
    statements: list[Statement] = Field(description="Empty list when status is not_covered")
    gaps: list[str] = Field(
        description="What the passages do not cover; no citations; may be empty"
    )


# --- Backends ------------------------------------------------------------------------------------
@dataclass
class LLMResult:
    answer: BaseModel | None  # parsed output (ModelAnswer by default); None if unusable
    stop_reason: str
    model: str
    backend: str
    input_tokens: int = 0
    output_tokens: int = 0
    request_id: str = ""
    error: str = ""


class LLMBackend(Protocol):
    name: str
    model: str
    settings: dict

    def generate(
        self, system: str, user: str, output_format: type[BaseModel] = ...
    ) -> LLMResult: ...


class AnthropicBackend:
    """Claude through the Anthropic API, with structured outputs (`messages.parse`).

    Credentials are resolved by the SDK: ANTHROPIC_API_KEY (from .env) or an
    `ant auth login` profile. No sampling parameters: Claude Haiku 5.5 rejects non-default
    temperature, so answers are not fully deterministic (stated in the evaluation).
    """

    name = "anthropic"

    def __init__(self, model: str | None = None, effort: str = "medium", max_tokens: int = 4000):
        import anthropic

        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
        self.settings = {"effort": effort, "max_tokens": max_tokens}
        self.client = anthropic.Anthropic(timeout=60.0, max_retries=2)

    def generate(
        self, system: str, user: str, output_format: type[BaseModel] = ModelAnswer
    ) -> LLMResult:
        """One call; the output must follow `output_format` (the answer schema by default)."""
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=self.settings["max_tokens"],
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.settings["effort"]},
            output_format=output_format,
        )
        result = LLMResult(
            answer=None,
            stop_reason=str(response.stop_reason),
            model=response.model,
            backend=self.name,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            request_id=getattr(response, "_request_id", "") or "",
        )
        if response.stop_reason == "end_turn":
            result.answer = response.parsed_output
        elif response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            result.error = f"model refused: {getattr(details, 'category', None)}"
        else:  # e.g. max_tokens: the JSON may be cut off
            result.error = f"unexpected stop_reason {response.stop_reason}"
        return result


class OllamaBackend:
    """A local model served by Ollama: the "data stays on your machine" variant (FR-10, NFR-07).

    Optional and not evaluated in this project: a 3B model needs about 2-3 GB of free RAM and is
    slow on an 8 GB laptop. Anyone with the hardware can install Ollama, run
    `ollama pull llama3.2:3b` and set LLM_BACKEND=ollama: the prompt, the schema, the citation
    checks and the audit log stay exactly the same; only this class changes.

    Ollama's /api/chat accepts a JSON schema in `format` and constrains the output to it, so the
    same Pydantic schema is used as with the API. Unlike Haiku, temperature and seed can be fixed.
    Standard library only (urllib), so no extra dependency is installed for an optional feature.
    """

    name = "ollama"

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        num_ctx: int = 8192,
        timeout_s: float = 300.0,
        post=None,
    ):
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        # num_ctx: Ollama's default context is small; 5 passages + rules need about 4-6k tokens.
        self.settings = {"temperature": 0, "seed": 42, "num_ctx": num_ctx}
        self.timeout_s = timeout_s
        self._post = post or self._http_post  # injectable, so tests need no server

    def _http_post(self, url: str, payload: dict) -> dict:
        import json
        import urllib.error
        import urllib.request

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Ollama is not reachable at {self.host}: install it, run `ollama serve` "
                f"and `ollama pull {self.model}` ({exc})"
            ) from exc

    def generate(
        self, system: str, user: str, output_format: type[BaseModel] = ModelAnswer
    ) -> LLMResult:
        from pydantic import ValidationError

        data = self._post(
            f"{self.host}/api/chat",
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "format": output_format.model_json_schema(),
                "stream": False,
                "options": self.settings,
            },
        )
        stop = str(data.get("done_reason", ""))
        result = LLMResult(
            answer=None,
            stop_reason=stop,
            model=str(data.get("model", self.model)),
            backend=self.name,
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
        )
        if stop != "stop":  # e.g. "length": the JSON may be cut off
            result.error = f"unexpected done_reason {stop!r}"
            return result
        try:
            result.answer = output_format.model_validate_json(data["message"]["content"])
        except (KeyError, ValidationError) as exc:  # small models break the schema more often
            result.error = f"output does not match the schema: {exc}"
        return result


BACKENDS = ("anthropic", "ollama")


def get_backend(name: str | None = None) -> LLMBackend:
    """The backend named in LLM_BACKEND (.env); the API by default."""
    name = name or os.getenv("LLM_BACKEND", "anthropic")
    if name == "anthropic":
        return AnthropicBackend()
    if name == "ollama":
        return OllamaBackend()
    raise ValueError(f"Unknown LLM backend {name!r}; choose one of {BACKENDS}")


# --- Prompt -----------------------------------------------------------------------------------
def passage_ids(passages: pd.DataFrame) -> dict[str, str]:
    """Short IDs shown to the model -> chunk IDs. Short IDs are easier to copy correctly."""
    return {f"P{i}": cid for i, cid in enumerate(passages["chunk_id"], start=1)}


@cache
def short_names(path: Path = SOURCES_CSV) -> dict[str, str]:
    """doc_id -> short document name for citations, e.g. 'EU GMP Annex 11'."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["doc_id"]: r.get("short_name", "") for r in csv.DictReader(f)}


def document_label(row) -> str:
    """Short name if known, else the full title (never a bare date like 'January 2011')."""
    return short_names().get(row["doc_id"]) or row["title"]


def pages_label(row) -> str:
    start, end = int(row.page_start), int(row.page_end)
    return f"p. {start}" if start == end else f"pp. {start}-{end}"


def format_passages(passages: pd.DataFrame) -> str:
    blocks = []
    for pid, row in zip(passage_ids(passages), passages.itertuples(), strict=True):
        section = row.section or "n/a"
        blocks.append(
            f'<passage id="{pid}" document="{row.title}" issuer="{row.issuer}" '
            f'version="{row.version}" status="{row.status}" section="{section}" '
            f'pages="{pages_label(row)}">\n{row.text}\n</passage>'
        )
    return "\n\n".join(blocks)


def build_user_prompt(question: str, passages: pd.DataFrame) -> str:
    return (
        f"<passages>\n{format_passages(passages)}\n</passages>\n\n"
        f"<question>\n{question}\n</question>\n\n"
        "Answer using only the passages above, following the rules."
    )


def prompt_sha256() -> str:
    """Fingerprint of the system prompt, logged with every answer (NFR-02)."""
    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


# --- Validation (our code checks the model) ---------------------------------------------------------
@dataclass
class Validation:
    invented_citations: list[str] = field(default_factory=list)  # IDs not among the passages
    uncited_statements: int = 0
    inconsistent: bool = False  # e.g. not_covered but with statements, answered with none

    @property
    def ok(self) -> bool:
        return not (self.invented_citations or self.uncited_statements or self.inconsistent)


def validate(answer: ModelAnswer, valid_ids: set[str]) -> Validation:
    v = Validation()
    for st in answer.statements:
        if not st.citations:
            v.uncited_statements += 1
        v.invented_citations += [c for c in st.citations if c not in valid_ids]
    if answer.status == "not_covered" and answer.statements:
        v.inconsistent = True
    if answer.status == "answered" and not answer.statements:
        v.inconsistent = True
    return v


# --- One question end to end ----------------------------------------------------------------------
@dataclass
class AnswerRecord:
    question: str
    status: str  # answered | not_covered | invalid | error
    statements: list[Statement]
    passages: pd.DataFrame
    id_map: dict[str, str]
    llm: LLMResult
    validation: Validation | None
    latency_s: float
    gaps: list[str] = field(default_factory=list)  # what the passages do not cover (v1.1)

    def render(self) -> str:
        """Plain-text answer with citations resolved to document, section and page."""
        if self.status == "not_covered":
            return NOT_COVERED
        if self.status in ("invalid", "error"):
            reason = self.llm.error or "the citations did not pass validation"
            return f"No reliable answer could be produced ({reason}). See the passages below."
        lines = []
        for st in self.statements:
            refs = "; ".join(self.citation_label(c) for c in st.citations)
            lines.append(f"- {st.text} [{refs}]")
        for gap in self.gaps:
            lines.append(f"- Not covered by the retrieved passages: {gap}")
        return "\n".join(lines)

    def citation_label(self, pid: str) -> str:
        row = self.passages.iloc[int(pid[1:]) - 1]
        section = f", section {row['section']}" if row["section"] else ""
        return f"{pid}: {document_label(row)}{section}, {pages_label(row)}"


def answer_question(question: str, retriever, backend: LLMBackend, k: int = 5) -> AnswerRecord:
    """Retrieve the top-k passages, then answer from them (flow steps 2-7)."""
    started = time.perf_counter()
    passages = retriever.search(question, k=k).reset_index(drop=True)
    record = answer_from_passages(question, passages, backend)
    record.latency_s = round(time.perf_counter() - started, 3)
    return record


def answer_from_passages(
    question: str, passages: pd.DataFrame, backend: LLMBackend
) -> AnswerRecord:
    """Generate and validate an answer from passages already retrieved (flow steps 4-7)."""
    started = time.perf_counter()
    passages = passages.reset_index(drop=True)
    id_map = passage_ids(passages)
    try:
        llm = backend.generate(SYSTEM_PROMPT, build_user_prompt(question, passages))
    except Exception as exc:  # network, auth, rate limit: logged, never hidden
        llm = LLMResult(None, "exception", backend.model, backend.name, error=repr(exc))

    validation, statements, gaps = None, [], []
    if llm.answer is None:
        status = "error"
    else:
        validation = validate(llm.answer, set(id_map))
        statements = llm.answer.statements
        gaps = llm.answer.gaps
        status = llm.answer.status if validation.ok else "invalid"
    return AnswerRecord(
        question=question,
        status=status,
        statements=statements,
        passages=passages,
        id_map=id_map,
        llm=llm,
        validation=validation,
        latency_s=round(time.perf_counter() - started, 3),
        gaps=gaps,
    )


# --- Baseline without retrieval ------------------------------------------------------------------
# Same model and output format, but no passages: the model answers from its own knowledge.
# Used only in the evaluation, to show what retrieval adds (verifiable sources, refusals).
NO_RAG_PROMPT_VERSION = "1.1"  # 1.1: says to leave the new "gaps" field empty
NO_RAG_SYSTEM_PROMPT = """You answer questions from regulatory affairs and clinical operations \
specialists in the pharmaceutical industry, from your own knowledge of EMA, FDA, ICH and European \
Commission guidance. No documents are provided.

Rules:
1. Split the answer into short statements. Leave the citations list empty: there are no passages.
2. If you do not know, or the question is outside pharmaceutical regulatory guidance, set status \
to "not_covered" and return no statements.
3. Leave the gaps list empty.
"""


def answer_without_retrieval(question: str, backend: LLMBackend) -> LLMResult:
    try:
        return backend.generate(NO_RAG_SYSTEM_PROMPT, f"<question>\n{question}\n</question>")
    except Exception as exc:
        return LLMResult(None, "exception", backend.model, backend.name, error=repr(exc))
