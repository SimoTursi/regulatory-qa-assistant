"""Tests for prompt building, citation validation, refusal handling and the audit log.

No API call: a fake backend returns hand-written structured answers, so we test our own
safeguards (the code that checks the model), offline and for free.
"""

import json

import pandas as pd

from regqa import audit, generate
from regqa.generate import LLMResult, ModelAnswer, Statement


def toy_passages() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "chunk_id": ["annex11::0010", "part11::0003"],
            "doc_id": ["ec_gmp_annex11", "part11"],
            "doc_sha256": ["aaa", "bbb"],
            "title": ["EU GMP Annex 11", "FDA Part 11 guidance"],
            "issuer": ["EC", "FDA"],
            "version": ["Annex 11 (2011)", "Part 11 (2003)"],
            "status": ["final", "final"],
            "section": ["14", ""],
            "page_start": [4, 7],
            "page_end": [4, 8],
            "text": [
                "Electronic records may be signed electronically.",
                "Part 11 applies to records in electronic form.",
            ],
            "source_url": ["https://example.org/a11.pdf", "https://example.org/p11.pdf"],
            "score": [0.03, 0.02],
            "rank": [1, 2],
        }
    )


class FakeRetriever:
    name = "fake"

    def search(self, query, k=5):
        return toy_passages().head(k)


class FakeBackend:
    name = "fake"
    model = "fake-model"
    settings = {"effort": "none"}

    def __init__(self, answer=None, error="", raise_exc=None):
        self.answer, self.error, self.raise_exc = answer, error, raise_exc
        self.last_user_prompt = ""

    def generate(self, system, user):
        if self.raise_exc:
            raise self.raise_exc
        self.last_user_prompt = user
        stop = "end_turn" if self.answer else "refusal"
        return LLMResult(self.answer, stop, self.model, self.name, 100, 20, "req_1", self.error)


def answered(*statements) -> ModelAnswer:
    return ModelAnswer(
        gaps=[],
        status="answered",
        statements=[Statement(text=t, citations=c) for t, c in statements],
    )


# --- Prompt ---------------------------------------------------------------------------------------
def test_passages_get_short_ids_mapped_to_chunk_ids():
    assert generate.passage_ids(toy_passages()) == {"P1": "annex11::0010", "P2": "part11::0003"}


def test_prompt_contains_passages_metadata_and_question():
    prompt = generate.build_user_prompt("Can we sign electronically?", toy_passages())
    assert '<passage id="P1" document="EU GMP Annex 11"' in prompt
    assert 'section="14"' in prompt and 'pages="p. 4"' in prompt
    assert 'section="n/a"' in prompt and 'pages="pp. 7-8"' in prompt
    assert "<question>\nCan we sign electronically?\n</question>" in prompt


def test_system_prompt_states_the_rules():
    sp = generate.SYSTEM_PROMPT
    assert "only the information in the passages" in sp
    assert "not_covered" in sp and "Cite only IDs" in sp
    assert generate.DISCLAIMER in sp


def test_prompt_hash_is_stable():
    assert generate.prompt_sha256() == generate.prompt_sha256()
    assert len(generate.prompt_sha256()) == 64


# --- Validation ----------------------------------------------------------------------------------------
def test_valid_answer_passes():
    v = generate.validate(answered(("Records may be signed electronically.", ["P1"])), {"P1", "P2"})
    assert v.ok


def test_invented_citation_is_caught():
    v = generate.validate(answered(("Signatures are mandatory.", ["P1", "P7"])), {"P1", "P2"})
    assert not v.ok and v.invented_citations == ["P7"]


def test_uncited_statement_is_caught():
    v = generate.validate(answered(("Something from memory.", [])), {"P1"})
    assert not v.ok and v.uncited_statements == 1


def test_not_covered_with_statements_is_inconsistent():
    bad = ModelAnswer(
        gaps=[], status="not_covered", statements=[Statement(text="x", citations=["P1"])]
    )
    assert generate.validate(bad, {"P1"}).inconsistent


def test_answered_without_statements_is_inconsistent():
    assert generate.validate(
        ModelAnswer(gaps=[], status="answered", statements=[]), {"P1"}
    ).inconsistent


# --- End to end with fakes ---------------------------------------------------------------------------
def test_answer_question_renders_resolved_citations():
    backend = FakeBackend(answered(("Electronic records may be signed electronically.", ["P1"])))
    record = generate.answer_question("Can we sign?", FakeRetriever(), backend, k=2)
    assert record.status == "answered"
    assert record.render() == (
        "- Electronic records may be signed electronically. [P1: EU GMP Annex 11, section 14, p. 4]"
    )
    assert "Can we sign?" in backend.last_user_prompt


def test_gaps_need_no_citation_and_are_shown_as_warnings():
    answer = ModelAnswer(
        status="answered",
        statements=[Statement(text="Records must be retained.", citations=["P1"])],
        gaps=["The passages do not give a retention period in years."],
    )
    record = generate.answer_question("q", FakeRetriever(), FakeBackend(answer), k=2)
    assert record.status == "answered"  # the uncited gap does not block the answer
    assert record.render().splitlines()[-1] == (
        "- Not covered by the retrieved passages: "
        "The passages do not give a retention period in years."
    )


def test_prompt_v1_1_separates_gaps_from_statements():
    assert generate.PROMPT_VERSION == "1.1"
    assert '"gaps" list, one short sentence each, without' in generate.SYSTEM_PROMPT
    assert "Never put such" in generate.SYSTEM_PROMPT


def test_not_covered_renders_the_fixed_sentence():
    backend = FakeBackend(ModelAnswer(gaps=[], status="not_covered", statements=[]))
    record = generate.answer_question("What is the price of aspirin?", FakeRetriever(), backend)
    assert record.status == "not_covered"
    assert record.render() == "The provided documents do not cover this."


def test_invented_citation_blocks_the_answer():
    backend = FakeBackend(answered(("Invented claim.", ["P9"])))
    record = generate.answer_question("q", FakeRetriever(), backend, k=2)
    assert record.status == "invalid"
    assert "No reliable answer" in record.render()
    assert "Invented claim" not in record.render()


def test_model_refusal_is_an_error_not_an_answer():
    record = generate.answer_question("q", FakeRetriever(), FakeBackend(error="model refused"))
    assert record.status == "error" and "model refused" in record.render()


def test_api_exception_is_caught_and_reported():
    backend = FakeBackend(raise_exc=ConnectionError("network down"))
    record = generate.answer_question("q", FakeRetriever(), backend)
    assert record.status == "error" and "network down" in record.llm.error


def test_citation_falls_back_to_the_title_for_unknown_documents():
    row = toy_passages().iloc[1]  # doc_id "part11" is not in data/sources.csv
    assert generate.document_label(row) == "FDA Part 11 guidance"


def test_every_source_has_a_short_name():
    names = generate.short_names()
    assert len(names) >= 20 and all(names.values())


def test_unknown_backend_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="Unknown LLM backend"):
        generate.get_backend("magic")


# --- Audit log -----------------------------------------------------------------------------------------
def make_entry():
    backend = FakeBackend(answered(("Records may be signed electronically.", ["P1"])))
    record = generate.answer_question("Can we sign?", FakeRetriever(), backend, k=2)
    return audit.build_entry(record, "fake-retriever", backend)


def test_audit_entry_has_the_required_fields():
    entry = make_entry()
    for key in ("timestamp_utc", "question", "retrieved", "model_returned", "prompt_version",
                "prompt_sha256", "status", "validation", "usage", "git_commit"):  # fmt: skip
        assert key in entry
    assert [r["chunk_id"] for r in entry["retrieved"]] == ["annex11::0010", "part11::0003"]
    assert entry["retrieved"][0]["passage_id"] == "P1"
    assert entry["answer"]["statements"][0]["citations"] == ["P1"]
    assert entry["validation"]["ok"] is True


def test_audit_log_appends_and_never_overwrites(tmp_path):
    log = tmp_path / "audit.jsonl"
    audit.append(make_entry(), log)
    audit.append(make_entry(), log)
    entries = audit.read_entries(log)
    assert len(entries) == 2
    assert entries[0]["entry_id"] != entries[1]["entry_id"]
    assert all(json.loads(line) for line in log.read_text().splitlines())


def test_audit_entry_contains_no_credentials(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-value")
    assert "sk-ant-secret-value" not in json.dumps(make_entry())


# --- Ollama backend (local variant; tested with a fake server response, no Ollama needed) -------
def ollama_with(reply: dict):
    sent = {}

    def fake_post(url, payload):
        sent["url"], sent["payload"] = url, payload
        return reply

    return generate.OllamaBackend(
        model="llama3.2:3b", host="http://ollama:11434/", post=fake_post
    ), sent


def test_ollama_sends_the_schema_and_fixed_sampling():
    content = '{"status": "not_covered", "statements": [], "gaps": []}'
    backend, sent = ollama_with({"message": {"content": content}, "done_reason": "stop"})
    backend.generate("system rules", "the question")
    payload = sent["payload"]
    assert sent["url"] == "http://ollama:11434/api/chat"
    assert payload["format"] == generate.ModelAnswer.model_json_schema()
    assert payload["options"]["temperature"] == 0 and payload["options"]["seed"] == 42
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]
    assert payload["stream"] is False


def test_ollama_answer_is_parsed_and_counted():
    content = (
        '{"status": "answered", "statements": [{"text": "X.", "citations": ["P1"]}], "gaps": []}'
    )
    backend, _ = ollama_with(
        {
            "model": "llama3.2:3b",
            "message": {"content": content},
            "done_reason": "stop",
            "prompt_eval_count": 1200,
            "eval_count": 40,
        }
    )
    result = backend.generate("s", "u")
    assert result.error == "" and result.answer.statements[0].citations == ["P1"]
    assert (result.backend, result.input_tokens, result.output_tokens) == ("ollama", 1200, 40)


def test_ollama_cut_off_or_broken_output_becomes_an_error():
    cut, _ = ollama_with({"message": {"content": '{"status": "ans'}, "done_reason": "length"})
    assert cut.generate("s", "u").answer is None
    broken, _ = ollama_with({"message": {"content": '{"status": "maybe"}'}, "done_reason": "stop"})
    result = broken.generate("s", "u")
    assert result.answer is None and "schema" in result.error


def test_ollama_errors_flow_into_a_normal_error_record():
    def no_server(url, payload):
        raise ConnectionError("Ollama is not reachable")

    backend = generate.OllamaBackend(post=no_server)
    record = generate.answer_from_passages("q?", toy_passages(), backend)
    assert record.status == "error" and "not reachable" in record.llm.error


def test_get_backend_builds_ollama_without_contacting_it(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    backend = generate.get_backend("ollama")
    assert backend.name == "ollama" and backend.model == "qwen2.5:3b"
