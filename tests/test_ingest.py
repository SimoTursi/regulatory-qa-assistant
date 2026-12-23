"""Tests for the ingest step. No network: downloads are replaced by a fake function."""

from collections import Counter

import pytest

from regqa import ingest

FAKE_PDF = b"%PDF-1.7\nfake content for tests\n%%EOF"


def make_source(doc_id: str, topic: str = "gcp") -> dict[str, str]:
    return {
        "doc_id": doc_id,
        "topic": topic,
        "issuer": "ICH",
        "title": f"Title {doc_id}",
        "version": "v1",
        "status": "final",
        "issue_date": "2025-01-01",
        "url": f"https://example.org/{doc_id}.pdf",
        "landing_page": "https://example.org/",
    }


def test_sha256_known_value(tmp_path):
    f = tmp_path / "abc.txt"
    f.write_bytes(b"abc")
    # Reference value for SHA-256("abc") from the FIPS 180-2 standard.
    assert (
        ingest.sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_is_pdf():
    assert ingest.is_pdf(FAKE_PDF)
    assert not ingest.is_pdf(b"<!DOCTYPE html><html>Access denied</html>")


def test_real_sources_file_is_valid():
    """data/sources.csv: unique IDs, known topics, https, and >= 4 documents per topic.

    Four documents per topic are needed to split the router data by document
    (train / validation / test never share a document).
    """
    sources = ingest.load_sources()
    counts = Counter(s["topic"] for s in sources)
    assert set(counts) == ingest.TOPICS
    assert min(counts.values()) >= 4


def test_duplicate_ids_are_rejected(tmp_path):
    path = tmp_path / "sources.csv"
    header = "doc_id,topic,issuer,title,version,status,issue_date,url,landing_page\n"
    line = "a,gcp,ICH,T,v1,final,2025,https://x.org/a.pdf,https://x.org\n"
    path.write_text(header + line + line)
    with pytest.raises(ValueError, match="Duplicate"):
        ingest.load_sources(path)


def test_ingest_downloads_and_hashes(tmp_path):
    rows, errors = ingest.ingest(
        [make_source("doc_a"), make_source("doc_b", "pv")],
        raw_dir=tmp_path,
        fetch=lambda url: FAKE_PDF,
        pause=0,
    )
    assert errors == []
    assert [r["doc_id"] for r in rows] == ["doc_a", "doc_b"]
    assert (tmp_path / "doc_a.pdf").read_bytes() == FAKE_PDF
    assert rows[0]["sha256"] == ingest.sha256_file(tmp_path / "doc_a.pdf")
    assert rows[0]["size_bytes"] == str(len(FAKE_PDF))


def test_html_error_page_is_not_saved(tmp_path):
    rows, errors = ingest.ingest(
        [make_source("doc_a")],
        raw_dir=tmp_path,
        fetch=lambda url: b"<html>Not found</html>",
        pause=0,
    )
    assert rows == []
    assert "not a PDF" in errors[0]
    assert not (tmp_path / "doc_a.pdf").exists()


def test_failed_download_does_not_stop_others(tmp_path):
    def flaky(url: str) -> bytes:
        if "doc_a" in url:
            raise RuntimeError("HTTP 404")
        return FAKE_PDF

    rows, errors = ingest.ingest(
        [make_source("doc_a"), make_source("doc_b")], raw_dir=tmp_path, fetch=flaky, pause=0
    )
    assert [r["doc_id"] for r in rows] == ["doc_b"]
    assert len(errors) == 1 and "doc_a" in errors[0]


def test_rerun_keeps_download_date_and_skips_download(tmp_path):
    first, _ = ingest.ingest(
        [make_source("doc_a")], raw_dir=tmp_path, fetch=lambda url: FAKE_PDF, pause=0
    )
    previous = {r["doc_id"]: r for r in first}

    def must_not_download(url: str) -> bytes:
        raise AssertionError("existing file should not be downloaded again")

    second, _ = ingest.ingest(
        [make_source("doc_a")],
        raw_dir=tmp_path,
        previous=previous,
        fetch=must_not_download,
        pause=0,
    )
    assert second[0]["download_date_utc"] == first[0]["download_date_utc"]
    assert second[0]["sha256"] == first[0]["sha256"]


def test_manually_placed_file_is_recorded_as_manual(tmp_path):
    """A PDF saved by hand in data/raw/ is hashed and marked 'manual', with no download."""
    (tmp_path / "doc_a.pdf").write_bytes(FAKE_PDF)

    def must_not_download(url: str) -> bytes:
        raise AssertionError("manual file should not be downloaded")

    rows, errors = ingest.ingest(
        [make_source("doc_a")], raw_dir=tmp_path, fetch=must_not_download, pause=0
    )
    assert errors == []
    assert rows[0]["acquisition"] == "manual"
    assert rows[0]["sha256"] == ingest.sha256_file(tmp_path / "doc_a.pdf")


def test_script_download_is_recorded_as_script_on_rerun(tmp_path):
    first, _ = ingest.ingest(
        [make_source("doc_a")], raw_dir=tmp_path, fetch=lambda url: FAKE_PDF, pause=0
    )
    second, _ = ingest.ingest(
        [make_source("doc_a")],
        raw_dir=tmp_path,
        previous={r["doc_id"]: r for r in first},
        pause=0,
    )
    assert first[0]["acquisition"] == second[0]["acquisition"] == "script"


def test_existing_non_pdf_file_is_rejected(tmp_path):
    (tmp_path / "doc_a.pdf").write_bytes(b"<html>saved the web page by mistake</html>")
    rows, errors = ingest.ingest([make_source("doc_a")], raw_dir=tmp_path, pause=0)
    assert rows == [] and "not a PDF" in errors[0]


def test_bot_protection_is_not_retried(monkeypatch):
    calls = []

    class FakeResponse:
        url = "https://www.fda.gov/apology_objects/abuse-detection-apology.html"
        status_code = 404

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse()

    monkeypatch.setattr(ingest.requests, "get", fake_get)
    with pytest.raises(ingest.BlockedError):
        ingest.download_pdf("https://www.fda.gov/media/1/download")
    assert len(calls) == 1  # no retries, no workaround


def test_verify_detects_changed_file(tmp_path):
    rows, _ = ingest.ingest(
        [make_source("doc_a")], raw_dir=tmp_path, fetch=lambda url: FAKE_PDF, pause=0
    )
    ingest.write_manifest(rows, tmp_path / "manifest.csv")
    assert ingest.verify_manifest(tmp_path) == []

    (tmp_path / "doc_a.pdf").write_bytes(FAKE_PDF + b"tampered")
    problems = ingest.verify_manifest(tmp_path)
    assert problems and "hash mismatch" in problems[0]
