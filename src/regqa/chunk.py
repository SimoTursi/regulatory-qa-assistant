"""Extract text from the source PDFs and split it into chunks with metadata.

Usage:
    python -m regqa.chunk     # writes data/processed/chunks.parquet

Pipeline for each document:
  1. extract the text of every page (pypdf);
  2. clean it: drop repeated headers/footers, page numbers, table-of-contents lines and
     margin line numbers; join words hyphenated across lines;
  3. split it into *blocks* at section markers (e.g. "4.2", "VI.C.1.2.", "Q3.", "A. Title");
  4. pack consecutive blocks of the same section into chunks of at most MAX_WORDS words,
     splitting long blocks at sentence boundaries with a small overlap.

Every chunk keeps: document, section, nearest heading, first/last PDF page, source URL.
Pages are *physical* PDF pages (what a PDF viewer shows), not the page number printed
on the page, so that a link like `...pdf#page=12` opens the right page.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_CSV = RAW_DIR / "manifest.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNKS_PATH = PROCESSED_DIR / "chunks.parquet"

CHUNKER_VERSION = "1.2"
# ~300 words is about 400 tokens, below the 512-token limit of small embedding models.
MAX_WORDS = 300
OVERLAP_WORDS = 50
# A group smaller than this (e.g. a heading alone) is merged with the next block,
# even if the next block belongs to another section.
MIN_GROUP_WORDS = 50
HEADING_MAX_CHARS = 90
# In documents with sub-sections, a bare "N. Title" without a following "N.1" must be short
# (e.g. Annex 11 "5. Data") or in capitals to count as a section; long lines are list items.
SHORT_HEADING_CHARS = 50
# How many following lines to look at when deciding if a bare "3." starts section 3.
LOOKAHEAD_LINES = 12
# A line ending with one of these words is a wrapped sentence, not a heading.
STOPWORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or",
             "the", "to", "with"}  # fmt: skip

# --- Regular expressions -------------------------------------------------------------
# Numeric markers need a dot or a sub-level ("4." or "4.2"), so "21 CFR" is not a section.
NUMERIC_MARKER = re.compile(r"^(\d{1,2})(?:(?:\.\d{1,2})+\.?|\.)(?=\s)")
ROMAN_SUBSECTION = re.compile(r"^[IVX]{1,5}\.[A-Z](\.\d{1,2})*\.?(?=\s)")  # GVP: VI.C.1.2.
ROMAN_SECTION = re.compile(r"^[IVX]{1,5}\.(?=\s+[A-Z])")  # FDA: "I. INTRODUCTION"
QUESTION_MARKER = re.compile(r"^Q\d{1,3}\.(?=\s)")  # FDA Q&A: "Q12."
LETTER_MARKER = re.compile(r"^[A-Z]\.(?=\s+[A-Z])")  # FDA: "A. Electronic Records"
# ICH appendices "A.1", "A.3.4." and EMA annexes "A2.1" (a letter alone is not enough).
LETTER_NUMERIC = re.compile(r"^[A-Z](?:\.\d{1,2}(?:\.\d{1,2})*|\d{1,2}(?:\.\d{1,2})+)\.?(?=\s)")
# "III. ANNEX 1", "Annex 2 Computerised systems validation", "ANNEX I: ..." start a new part;
# "Annex 1, Sections 3.6.6" (a cross-reference) does not.
PART_LINE = re.compile(
    r"^(?:[IVX]{1,5}\.\s+)?(ANNEX|Annex|APPENDIX|Appendix)\s+([0-9]{1,2}|[IVX]{1,4}|[A-Z])"
    r"(?=\s*[:.]?\s*$|\s*[:.]\s+[A-Z]|\s+[A-Z])"
)
TOC_LINE = re.compile(r"(\.\s?){4,}\s*\d+\s*$|…{2,}\s*\d+\s*$")
PAGE_NUMBER_LINE = re.compile(
    r"^(page\s+)?\d{1,3}(\s*(/|of)\s*\d{1,3})?$|^[ivxlc]{1,6}$", re.IGNORECASE
)
TRAILING_LINE_NUMBER = re.compile(r"\s+\d{1,4}$")
SENTENCE_END = re.compile(r"(?<=[.;:?!])\s+(?=[A-Z•(\"“])")


@dataclass
class Line:
    text: str
    page: int  # physical PDF page, 1-based


@dataclass
class Block:
    """Text between two section markers."""

    part: str
    section: str
    heading: str
    lines: list[Line] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(word for word, _ in self.tokens)

    @property
    def tokens(self) -> list[tuple[str, int]]:
        """Words with the page each one is on, so a piece of a long block knows its pages."""
        return tokenize(self.lines)

    @property
    def page_start(self) -> int:
        return self.lines[0].page

    @property
    def page_end(self) -> int:
        return self.lines[-1].page


# --- 1. Extraction ---------------------------------------------------------------------
def extract_pages(pdf_path: Path) -> list[str]:
    """Return the raw text of each page (empty string if a page has no extractable text)."""
    reader = PdfReader(pdf_path)
    return [page.extract_text() or "" for page in reader.pages]


# --- 2. Cleaning -----------------------------------------------------------------------
def normalise_for_repeat(line: str) -> str:
    """Digits become '#', so 'Page 3/144' and 'Page 4/144' count as the same line."""
    return re.sub(r"\d+", "#", line.strip().lower())


def find_repeated_lines(pages: list[list[str]], min_share: float = 0.5) -> set[str]:
    """Lines (normalised) that appear on at least `min_share` of pages: headers/footers."""
    if len(pages) < 4:
        return set()
    counts = Counter()
    for page in pages:
        counts.update({normalise_for_repeat(ln) for ln in page if ln.strip()})
    return {ln for ln, c in counts.items() if c >= min_share * len(pages)}


def strip_margin_line_numbers(page_lines: list[str]) -> list[str]:
    """Remove line numbers printed in the margin (FDA drafts), if most lines on the page have one."""
    non_empty = [ln for ln in page_lines if ln.strip()]
    if not non_empty:
        return page_lines
    numbered = sum(1 for ln in non_empty if TRAILING_LINE_NUMBER.search(ln.rstrip()))
    if numbered / len(non_empty) < 0.6:
        return page_lines
    return [TRAILING_LINE_NUMBER.sub("", ln.rstrip()) for ln in page_lines]


def is_toc_page(page_lines: list[str]) -> bool:
    """A table-of-contents page has many 'Title ....... 12' lines; it is dropped entirely."""
    non_empty = [ln for ln in page_lines if ln.strip()]
    toc = sum(1 for ln in non_empty if TOC_LINE.search(ln.strip()))
    return toc >= 5 or (bool(non_empty) and toc / len(non_empty) >= 0.3)


def clean_pages(raw_pages: list[str]) -> tuple[list[Line], dict[str, int]]:
    """Turn raw page texts into a flat list of clean lines, with counts of what was removed."""
    split_pages = [p.splitlines() for p in raw_pages]
    # TOC pages are detected on the raw lines: their page numbers would otherwise be
    # removed by the margin-line-number filter, and the TOC pattern would no longer match.
    toc_flags = [is_toc_page(p) for p in split_pages]
    pages = [strip_margin_line_numbers(p) for p in split_pages]
    repeated = find_repeated_lines(pages)
    stats = Counter()
    lines: list[Line] = []
    for page_no, page_lines in enumerate(pages, start=1):
        if toc_flags[page_no - 1]:
            stats["toc_pages"] += 1
            continue
        for raw in page_lines:
            text = " ".join(raw.split())  # collapse whitespace
            if not text:
                continue
            if normalise_for_repeat(text) in repeated:
                stats["header_footer_lines"] += 1
            elif PAGE_NUMBER_LINE.match(text):
                stats["page_number_lines"] += 1
            elif TOC_LINE.search(text):
                stats["toc_lines"] += 1
            else:
                lines.append(Line(text, page_no))
    return lines, dict(stats)


def join_lines(texts: list[str]) -> str:
    """Join lines into running text; 'life-' + 'threatening' becomes 'life-threatening'."""
    out = ""
    for t in texts:
        if out.endswith("-") and t[:1].islower():
            out += t
        elif out:
            out += " " + t
        else:
            out = t
    return out


def tokenize(lines: list[Line]) -> list[tuple[str, int]]:
    """Split lines into (word, page) pairs, joining words hyphenated across lines."""
    tokens: list[tuple[str, int]] = []
    for line in lines:
        words = line.text.split()
        if tokens and words and tokens[-1][0].endswith("-") and words[0][:1].islower():
            tokens[-1] = (tokens[-1][0] + words[0], tokens[-1][1])
            words = words[1:]
        tokens.extend((w, line.page) for w in words)
    return tokens


# --- 3. Section detection --------------------------------------------------------------
def is_heading_like(rest: str) -> bool:
    """A short line that does not end like a sentence is probably a heading.

    A line ending with a word like "of" or "and" is a sentence wrapped onto the next line;
    a line with a sentence ending inside it ("APIs. Releasing ...") is running text.
    """
    rest = rest.rstrip()
    if len(rest) > HEADING_MAX_CHARS or rest.endswith((".", ";", ",", "-")):
        return False
    if re.search(r"[a-z)][.;]\s+[A-Z]", rest):
        return False
    last_word = rest.split()[-1].lower() if rest.split() else ""
    return last_word not in STOPWORDS


BARE_NUMBER = re.compile(r"^\d{1,2}\.\s")


def first_subsection_follows(top: int, upcoming: list[str]) -> bool:
    """True if "<top>.1" appears in the next lines before any other bare "N." item.

    "2. Informed consent ..." followed by "2.1 ..." is a section; "3. Reviewing ..." followed
    by "4. Making sure ..." is an item of a numbered list.
    """
    first_sub = re.compile(rf"^{top}\.1(?!\d)")
    for line in upcoming:
        if first_sub.match(line):
            return True
        if BARE_NUMBER.match(line):
            return False
    return False


def detect_marker(
    text: str, last_top: int | None, multilevel: bool = False, upcoming: list[str] | None = None
) -> tuple[str, bool] | None:
    """Return (section_id, is_heading) if the line starts a new section, else None.

    Rules for numeric markers, to avoid taking numbered lists for sections:
    - the number must continue the numbering (same or next top-level number); a restart
      at "1." is accepted only on a heading that is in capitals or is followed by "1.1"
      (e.g. "1. INSTITUTIONAL REVIEW BOARD" at the start of an annex);
    - once the document uses sub-sections (`multilevel`, e.g. "2.13" was seen), a bare "3."
      that is not a short or capitalised heading counts as a new section only if "3.1"
      follows within LOOKAHEAD_LINES lines, before any other bare numbered item.
    """
    for pattern in (ROMAN_SUBSECTION, QUESTION_MARKER, ROMAN_SECTION):
        m = pattern.match(text)
        if m:
            return m.group(0).rstrip("."), is_heading_like(text[m.end() :].strip())
    m = LETTER_NUMERIC.match(text)
    if m:
        rest = text[m.end() :].strip()
        if rest and rest[0].isupper():
            return m.group(0).rstrip("."), is_heading_like(rest)
        return None
    m = LETTER_MARKER.match(text)
    if m:
        rest = text[m.end() :].strip()
        return (m.group(0).rstrip("."), True) if is_heading_like(rest) else None
    m = NUMERIC_MARKER.match(text)
    if m:
        section = m.group(0).rstrip(".")
        top = int(m.group(1))
        rest = text[m.end() :].strip()
        if not rest or not (rest[0].isupper() or rest[0] in '(“"'):
            return None
        heading = is_heading_like(rest)
        sub_follows = first_subsection_follows(top, upcoming or [])
        short_heading = heading and (rest.isupper() or len(rest) <= SHORT_HEADING_CHARS)
        if section.count(".") == 0 and multilevel and not short_heading and not sub_follows:
            return None
        continues = last_top is None or top in (last_top, last_top + 1)
        restart = top == 1 and heading and (rest.isupper() or sub_follows)
        if continues or restart:
            return section, heading
    return None


def split_into_blocks(lines: list[Line]) -> list[Block]:
    part, last_top, multilevel = "", None, False
    current = Block(part="", section="", heading="")
    blocks: list[Block] = []
    for i, line in enumerate(lines):
        part_match = PART_LINE.match(line.text)
        if part_match and len(line.text) <= HEADING_MAX_CHARS:
            part = f"{part_match.group(1).title()} {part_match.group(2)}"
            last_top = None  # numbering restarts inside an annex
        upcoming = [ln.text for ln in lines[i + 1 : i + 1 + LOOKAHEAD_LINES]]
        marker = detect_marker(line.text, last_top, multilevel, upcoming)
        if marker:
            section, heading_line = marker
            if current.lines:
                blocks.append(current)
            heading = line.text if heading_line else current.heading
            current = Block(part=part, section=section, heading=heading)
            first = section.split(".")[0]
            if first.isdigit():
                last_top = int(first)
                multilevel = multilevel or "." in section
            elif ROMAN_SECTION.match(line.text):
                last_top = None  # a new major part ("II. PRINCIPLES") restarts numbering
        elif part_match and current.lines and current.part != part:
            blocks.append(current)
            current = Block(part=part, section="", heading=line.text)
        current.lines.append(line)
    if current.lines:
        blocks.append(current)
    return blocks


# --- 4. Chunking -----------------------------------------------------------------------
Token = tuple[str, int]  # (word, physical page)


def split_tokens(tokens: list[Token], max_words: int, overlap: int) -> list[list[Token]]:
    """Split words into pieces of <= max_words at sentence ends, sharing ~overlap words.

    A sentence ends at a word ending in . ; : ? ! followed by a word starting with a capital
    letter, a bullet or an opening bracket/quote.
    """
    sentences: list[list[Token]] = []
    current_sentence: list[Token] = []
    for i, tok in enumerate(tokens):
        current_sentence.append(tok)
        nxt = tokens[i + 1][0] if i + 1 < len(tokens) else ""
        if (
            tok[0].endswith((".", ";", ":", "?", "!"))
            and nxt[:1]
            and (nxt[0].isupper() or nxt[0] in '•("“')
        ):
            sentences.append(current_sentence)
            current_sentence = []
    if current_sentence:
        sentences.append(current_sentence)

    pieces: list[list[Token]] = []
    current: list[Token] = []
    for words in sentences:
        # A single sentence longer than the limit (e.g. a flattened table): cut by words.
        while len(words) > max_words:
            if current:
                pieces.append(current)
                current = []
            pieces.append(words[:max_words])
            words = words[max_words - overlap :]
        if current and len(current) + len(words) > max_words:
            pieces.append(current)
            current = current[-overlap:] if overlap else []
            if len(current) + len(words) > max_words:
                current = []  # overlap would push the piece over the limit
        current = current + words
    if current:
        pieces.append(current)
    return pieces


def split_long_text(text: str, max_words: int, overlap: int) -> list[str]:
    """Text-only version of split_tokens (pages ignored)."""
    tokens = [(w, 0) for w in text.split()]
    return [" ".join(w for w, _ in piece) for piece in split_tokens(tokens, max_words, overlap)]


def section_key(block: Block) -> tuple[str, str]:
    """Blocks are normally packed together only if they share part and top-level section."""
    return block.part, block.section.split(".")[0]


def section_label(first: Block, last: Block) -> str:
    if first.section == last.section:
        return first.section
    return f"{first.section}–{last.section}" if first.section else last.section


def make_chunks(
    blocks: list[Block],
    max_words: int = MAX_WORDS,
    overlap: int = OVERLAP_WORDS,
    min_group: int = MIN_GROUP_WORDS,
) -> list[dict]:
    """Pack consecutive blocks into chunks of <= max_words; split blocks that are too long.

    - Blocks of the same part and top-level section are packed together.
    - A group smaller than `min_group` words (typically a heading alone) is joined to the
      next block even across sections, so headings are not left as tiny chunks.
    - Pages come from the words actually in the chunk, not from the whole section.
    """
    chunks: list[dict] = []

    def emit(first: Block, last: Block, tokens: list[Token]) -> None:
        chunks.append(
            {
                "part": first.part or last.part,
                "section": section_label(first, last),
                "heading": first.heading or last.heading,
                "page_start": tokens[0][1],
                "page_end": tokens[-1][1],
                "text": " ".join(w for w, _ in tokens),
                "n_words": len(tokens),
            }
        )

    def group_tokens(group: list[Block]) -> list[Token]:
        return [tok for b in group for tok in b.tokens]

    group: list[Block] = []
    group_words = 0
    for block in blocks:
        tokens = block.tokens
        if len(tokens) > max_words:
            lead: list[Token] = []
            if group and group_words < min_group:
                lead = group_tokens(group)  # e.g. a heading: keep it with its text
            elif group:
                emit(group[0], group[-1], group_tokens(group))
            pieces = split_tokens(lead + tokens, max_words, overlap)
            for n, piece in enumerate(pieces):
                first = group[0] if (lead and n == 0) else block
                emit(first, block, piece)
            group, group_words = [], 0
            continue
        fits = group_words + len(tokens) <= max_words
        new_section = group and section_key(block) != section_key(group[0])
        if group and (not fits or (new_section and group_words >= min_group)):
            emit(group[0], group[-1], group_tokens(group))
            group, group_words = [], 0
        group.append(block)
        group_words += len(tokens)
    if group:
        emit(group[0], group[-1], group_tokens(group))
    return chunks


# --- Whole pipeline --------------------------------------------------------------------
def chunk_document(pdf_path: Path, meta: dict[str, str]) -> tuple[list[dict], dict]:
    """Chunk one document. Returns (chunks with metadata, per-document statistics)."""
    raw_pages = extract_pages(pdf_path)
    lines, removed = clean_pages(raw_pages)
    blocks = split_into_blocks(lines)
    chunks = make_chunks(blocks)
    for i, c in enumerate(chunks):
        c.update(
            {
                "chunk_id": f"{meta['doc_id']}::{i:04d}",
                "doc_id": meta["doc_id"],
                "topic": meta["topic"],
                "issuer": meta["issuer"],
                "title": meta["title"],
                "version": meta["version"],
                "status": meta["status"],
                "source_url": meta["source_url"],
                "doc_sha256": meta["sha256"],
                "chunker_version": CHUNKER_VERSION,
            }
        )
    stats = {
        "doc_id": meta["doc_id"],
        "pages": len(raw_pages),
        "pages_without_text": sum(1 for p in raw_pages if len(p.strip()) < 50),
        "words_extracted": sum(len(p.split()) for p in raw_pages),
        "words_kept": sum(len(ln.text.split()) for ln in lines),
        "blocks": len(blocks),
        "sections_detected": len({b.section for b in blocks if b.section}),
        **{
            k: removed.get(k, 0)
            for k in ("header_footer_lines", "page_number_lines", "toc_lines", "toc_pages")
        },
    }
    return chunks, stats


COLUMNS = [
    "chunk_id", "doc_id", "topic", "issuer", "title", "version", "status", "part",
    "section", "heading", "page_start", "page_end", "n_words", "text", "source_url",
    "doc_sha256", "chunker_version",
]  # fmt: skip


def build_chunk_table(manifest_path: Path = MANIFEST_CSV, raw_dir: Path = RAW_DIR):
    """Chunk every document in the manifest. Returns (chunks DataFrame, stats DataFrame)."""
    import pandas as pd

    with manifest_path.open(newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    all_chunks, all_stats = [], []
    for meta in manifest:
        chunks, stats = chunk_document(raw_dir / meta["file"], meta)
        all_chunks.extend(chunks)
        all_stats.append(stats)
        print(f"  {meta['doc_id']:<24} pages={stats['pages']:4}  chunks={len(chunks):4}")
    return pd.DataFrame(all_chunks, columns=COLUMNS), pd.DataFrame(all_stats)


def main() -> None:
    import logging

    logging.getLogger("pypdf").setLevel(logging.ERROR)  # silence harmless PDF warnings
    from regqa import data_quality

    print("Chunking documents listed in data/raw/manifest.csv")
    chunks, stats = build_chunk_table()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    chunks.to_parquet(CHUNKS_PATH, index=False)
    stats.to_csv(PROCESSED_DIR / "doc_stats.csv", index=False)
    report = data_quality.write_report(chunks, stats)
    print(f"\n{len(chunks)} chunks -> {CHUNKS_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Data quality report -> {report.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
