"""Compute chunk embeddings once and cache them to disk.

Usage:
    python -m regqa.embed            # model from EMBEDDING_MODEL (default BAAI/bge-small-en-v1.5)
    python -m regqa.embed --force    # recompute even if the cache is valid

An embedding is a list of numbers (here 384) that represents the meaning of a text: texts
with similar meaning get vectors pointing in similar directions, even if they share no words
("keep records" / "records should be retained"). We embed every chunk once, save the matrix
as a .npy file, and at question time embed only the question.

Cache file: data/processed/embeddings_<model>.npy (float32, one row per chunk, same order as
chunks.parquet) plus a .json sidecar recording the model, the chunks file hash and library
versions. If chunks.parquet changes (new chunking), the hash no longer matches and the cache
is refused, so embeddings and chunks can never silently get out of step.

Memory: the model is about 130 MB on disk; with PyTorch loaded the process uses roughly
1 GB of RAM. Encoding runs on CPU in batches of 16 chunks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
CHUNKS_PATH = PROCESSED / "chunks.parquet"
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 16

# BGE v1.5 models are trained with this instruction in front of *queries* (not passages) for
# retrieval. The model card says it is optional for v1.5; we use it and can test without it.
QUERY_INSTRUCTIONS = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


def model_name_from_env() -> str:
    return os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)


def model_slug(model_name: str) -> str:
    """'BAAI/bge-small-en-v1.5' -> 'bge-small-en-v1.5' (safe for file names)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.split("/")[-1])


def cache_paths(model_name: str, processed: Path = PROCESSED) -> tuple[Path, Path]:
    # Append the suffix as text: Path.with_suffix would treat ".5" in "v1.5" as an extension.
    stem = f"embeddings_{model_slug(model_name)}"
    return processed / f"{stem}.npy", processed / f"{stem}.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def passage_texts(chunks: pd.DataFrame) -> list[str]:
    """Text embedded for each chunk: heading + body, like the BM25 index."""
    return (chunks["heading"].fillna("") + "\n" + chunks["text"]).str.strip().tolist()


def query_text(query: str, model_name: str) -> str:
    return QUERY_INSTRUCTIONS.get(model_name, "") + query


def load_model(model_name: str):
    """Load a sentence-transformers model on CPU (imported here: torch is slow to import)."""
    from sentence_transformers import SentenceTransformer

    # CPU, not the Apple GPU (MPS): fast enough for ~1,400 chunks and more reproducible.
    # Load from the local cache first: no network call, works offline (NFR-07). Download
    # only if the model is not cached yet (first run).
    try:
        return SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except OSError:
        return SentenceTransformer(model_name, device="cpu")


def encode(model, texts: list[str], batch_size: int = BATCH_SIZE, progress: bool = False):
    """Unit-length float32 vectors, so cosine similarity is a plain dot product."""
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=progress,
    )
    return np.asarray(vectors, dtype=np.float32)


def count_truncated(model, texts: list[str]) -> int:
    """How many texts exceed the model's token limit (the excess is cut off, not embedded)."""
    limit = model.max_seq_length
    lengths = [len(ids) for ids in model.tokenizer(texts, add_special_tokens=True)["input_ids"]]
    return sum(n > limit for n in lengths)


def load_embeddings(
    model_name: str, chunks_path: Path = CHUNKS_PATH, processed: Path = PROCESSED
) -> np.ndarray:
    """Load cached embeddings, refusing them if they were built from a different chunks file."""
    npy, meta_path = cache_paths(model_name, processed)
    if not npy.exists() or not meta_path.exists():
        raise FileNotFoundError(f"No embeddings for {model_name} in {processed}: run `make embed`")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["chunks_sha256"] != sha256_file(chunks_path):
        raise ValueError(
            f"{npy.name} was built from a different chunks.parquet: run `make embed` again"
        )
    vectors = np.load(npy)
    if vectors.shape[0] != meta["n_chunks"]:
        raise ValueError(f"{npy.name}: {vectors.shape[0]} rows, sidecar says {meta['n_chunks']}")
    return vectors


def build_embeddings(
    model_name: str,
    chunks_path: Path = CHUNKS_PATH,
    processed: Path = PROCESSED,
    force: bool = False,
) -> Path:
    npy, meta_path = cache_paths(model_name, processed)
    if not force:
        try:
            load_embeddings(model_name, chunks_path, processed)
            print(f"Cache is valid, nothing to do: {npy.name} (use --force to recompute)")
            return npy
        except (FileNotFoundError, ValueError) as exc:
            print(f"Computing embeddings ({exc})")

    chunks = pd.read_parquet(chunks_path)
    texts = passage_texts(chunks)
    print(f"Loading {model_name} (first run downloads it, about 130 MB)...")
    model = load_model(model_name)
    truncated = count_truncated(model, texts)
    print(f"Encoding {len(texts)} chunks in batches of {BATCH_SIZE} on CPU...")
    vectors = encode(model, texts, progress=True)

    np.save(npy, vectors)
    meta = {
        "model": model_name,
        "query_instruction": QUERY_INSTRUCTIONS.get(model_name, ""),
        "n_chunks": int(vectors.shape[0]),
        "dim": int(vectors.shape[1]),
        "max_seq_length": int(model.max_seq_length),
        "truncated_chunks": int(truncated),
        "chunks_sha256": sha256_file(chunks_path),
        "chunker_version": str(chunks["chunker_version"].iloc[0]),
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "libraries": {
            lib: version(lib) for lib in ("sentence-transformers", "torch", "transformers")
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"Saved {npy.relative_to(PROJECT_ROOT)}: {meta['n_chunks']} x {meta['dim']} "
        f"({npy.stat().st_size / 1e6:.1f} MB). "
        f"Chunks longer than {meta['max_seq_length']} tokens (tail cut off): {truncated}"
    )
    return npy


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Compute and cache chunk embeddings.")
    parser.add_argument("--model", default=None, help="sentence-transformers model name")
    parser.add_argument("--force", action="store_true", help="recompute even if cached")
    args = parser.parse_args(argv)
    build_embeddings(args.model or model_name_from_env(), force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
