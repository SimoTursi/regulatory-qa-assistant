"""Download the source documents listed in data/sources.csv and write a manifest with hashes.

Usage:
    python -m regqa.ingest            # download missing files, (re)write the manifest
    python -m regqa.ingest --force    # download everything again
    python -m regqa.ingest --verify   # only check that files match the hashes in the manifest

The manifest (data/raw/manifest.csv) records, for every document: source URL, download date,
version, SHA-256 hash and size. It is versioned in Git; the PDFs are not.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCES_CSV = PROJECT_ROOT / "data" / "sources.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_CSV = RAW_DIR / "manifest.csv"

# Topics used by the question router ("out_of_scope" is a router label, not a document topic).
TOPICS = {"gcp", "csv_di", "pv", "gmp", "submissions"}

MANIFEST_FIELDS = [
    "doc_id",
    "topic",
    "issuer",
    "title",
    "version",
    "status",
    "issue_date",
    "source_url",
    "landing_page",
    "file",
    "download_date_utc",
    "acquisition",
    "sha256",
    "size_bytes",
]

# A generic client name: no personal details are sent to external sites.
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; regqa-research-prototype/0.1)"}
PAUSE_SECONDS = 1.5  # be polite to the servers between downloads
MAX_ATTEMPTS = 3


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file, reading it in 1 MB blocks (low memory)."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def is_pdf(data: bytes) -> bool:
    """A real PDF starts with the bytes '%PDF'. Error pages (HTML) do not."""
    return data[:4] == b"%PDF"


def load_sources(path: Path = SOURCES_CSV) -> list[dict[str, str]]:
    """Read the list of documents to download and check it is well formed."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [r["doc_id"] for r in rows]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Duplicate doc_id in {path.name}: {sorted(duplicates)}")
    for r in rows:
        if r["topic"] not in TOPICS:
            raise ValueError(f"{r['doc_id']}: unknown topic {r['topic']!r}")
        if not r["url"].startswith("https://"):
            raise ValueError(f"{r['doc_id']}: URL must use https")
    return rows


def load_manifest(path: Path = MANIFEST_CSV) -> dict[str, dict[str, str]]:
    """Read an existing manifest, keyed by doc_id. Empty if there is none yet."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["doc_id"]: r for r in csv.DictReader(f)}


def write_manifest(rows: list[dict[str, str]], path: Path = MANIFEST_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class BlockedError(RuntimeError):
    """The server refuses automated downloads (e.g. FDA bot protection)."""


def download_pdf(url: str) -> bytes:
    """Download a URL and return its bytes. Retries on rate limits and server errors."""
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(url, headers=HEADERS, timeout=60)
            if "abuse-detection" in response.url:
                # The site refuses automated clients on purpose. We respect that: no retry,
                # no browser impersonation. The file must be downloaded manually.
                raise BlockedError(
                    "blocked by the site's bot protection; download it manually "
                    "(see instructions below)"
                )
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {response.status_code}")
            response.raise_for_status()
            return response.content
        except requests.RequestException as error:
            last_error = error
            if attempt < MAX_ATTEMPTS:
                time.sleep(5 * attempt)  # wait longer after each failure
    raise RuntimeError(f"Download failed after {MAX_ATTEMPTS} attempts: {last_error}")


def ingest(
    sources: list[dict[str, str]],
    raw_dir: Path = RAW_DIR,
    previous: dict[str, dict[str, str]] | None = None,
    fetch: Callable[[str], bytes] = download_pdf,
    force: bool = False,
    pause: float = PAUSE_SECONDS,
) -> tuple[list[dict[str, str]], list[str]]:
    """Download each source (unless already present) and build the manifest rows.

    Returns (manifest_rows, errors). `fetch` is a parameter so tests can run without network.
    """
    previous = previous or {}
    rows: list[dict[str, str]] = []
    errors: list[str] = []
    raw_dir.mkdir(parents=True, exist_ok=True)

    for src in sources:
        doc_id = src["doc_id"]
        target = raw_dir / f"{doc_id}.pdf"
        downloaded_now = False

        if force or not target.exists():
            try:
                data = fetch(src["url"])
            except Exception as error:  # report and continue with the other documents
                errors.append(f"{doc_id}: {error}")
                print(f"  ERROR    {doc_id}: {error}")
                continue
            if not is_pdf(data):
                errors.append(f"{doc_id}: response is not a PDF (first bytes: {data[:20]!r})")
                print(f"  ERROR    {doc_id}: not a PDF")
                continue
            tmp = target.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(target)  # atomic rename: never leaves a half-written PDF
            downloaded_now = True
            if pause:
                time.sleep(pause)

        if not downloaded_now:
            with target.open("rb") as f:
                if not is_pdf(f.read(4)):
                    errors.append(f"{doc_id}: existing file {target.name} is not a PDF")
                    print(f"  ERROR    {doc_id}: existing file is not a PDF")
                    continue

        digest = sha256_file(target)
        old = previous.get(doc_id, {})
        unchanged = old.get("sha256") == digest
        # Keep the original date if the file is unchanged, so reruns are reproducible.
        if not downloaded_now and unchanged and old.get("download_date_utc"):
            download_date = old["download_date_utc"]
        else:
            download_date = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        # How the file was obtained: by this script, or placed in data/raw/ by hand.
        if downloaded_now:
            acquisition = "script"
        elif unchanged and old:
            acquisition = old.get("acquisition") or "script"
        else:
            acquisition = "manual"

        rows.append(
            {
                "doc_id": doc_id,
                "topic": src["topic"],
                "issuer": src["issuer"],
                "title": src["title"],
                "version": src["version"],
                "status": src["status"],
                "issue_date": src["issue_date"],
                "source_url": src["url"],
                "landing_page": src["landing_page"],
                "file": target.name,
                "download_date_utc": download_date,
                "acquisition": acquisition,
                "sha256": digest,
                "size_bytes": str(target.stat().st_size),
            }
        )
        labels = {"script": "KEEP    ", "manual": "MANUAL  "}
        action = "DOWNLOAD" if downloaded_now else labels[acquisition]
        print(f"  {action} {doc_id:<24} {int(rows[-1]['size_bytes']) / 1e6:6.2f} MB")

    return rows, errors


def verify_manifest(
    raw_dir: Path = RAW_DIR, manifest: dict[str, dict[str, str]] | None = None
) -> list[str]:
    """Check every file listed in the manifest exists and has the recorded hash."""
    manifest = load_manifest(raw_dir / "manifest.csv") if manifest is None else manifest
    problems = []
    for doc_id, row in manifest.items():
        path = raw_dir / row["file"]
        if not path.exists():
            problems.append(f"{doc_id}: file missing")
        elif sha256_file(path) != row["sha256"]:
            problems.append(f"{doc_id}: hash mismatch (file changed since download)")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download all files again")
    parser.add_argument("--verify", action="store_true", help="only verify hashes")
    args = parser.parse_args(argv)

    if args.verify:
        problems = verify_manifest()
        for p in problems:
            print(f"  PROBLEM  {p}")
        print(f"Verified manifest: {len(problems)} problem(s).")
        return 1 if problems else 0

    sources = load_sources()
    print(f"Ingesting {len(sources)} documents into {RAW_DIR.relative_to(PROJECT_ROOT)}/")
    rows, errors = ingest(sources, previous=load_manifest(), force=args.force)
    write_manifest(rows)
    total_mb = sum(int(r["size_bytes"]) for r in rows) / 1e6
    print(f"\nManifest: {len(rows)} documents, {total_mb:.1f} MB -> {MANIFEST_CSV.name}")
    if errors:
        print(f"{len(errors)} error(s):")
        for e in errors:
            print(f"  - {e}")
        missing = {r["doc_id"] for r in sources} - {r["doc_id"] for r in rows}
        print("\nTo add a missing document by hand: open its landing page in a browser,")
        print("download the PDF and save it in data/raw/ with this exact name, then rerun.")
        for src in sources:
            if src["doc_id"] in missing:
                print(f"  data/raw/{src['doc_id']}.pdf  <-  {src['landing_page']}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
