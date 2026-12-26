"""Tests for text cleaning, section detection and chunking (synthetic text, no PDFs needed)."""

from regqa.prepare import chunk
from regqa.prepare.chunk import Block, Line


def lines_of(*texts: str, page: int = 1) -> list[Line]:
    return [Line(t, page) for t in texts]


# --- Cleaning ----------------------------------------------------------------------------
def test_repeated_header_and_page_numbers_are_removed():
    bodies = ["Consent is required.", "Sponsors oversee trials.", "Data must be reliable.",
              "Risks are assessed.", "Records are retained."]  # fmt: skip
    pages = [f"ICH E6(R3) Guideline\n{n}\n{body}" for n, body in enumerate(bodies, start=1)]
    lines, stats = chunk.clean_pages(pages)
    assert [ln.text for ln in lines] == bodies
    # Header and page number both repeat on every page (digits are normalised): 2 x 5 lines.
    assert stats["header_footer_lines"] == 10


def test_header_with_changing_page_number_is_removed():
    bodies = ["Alpha text.", "Beta text.", "Gamma text.", "Delta text.", "Epsilon text."]
    pages = [
        f"GVP Module VI EMA/873138/2011 Rev 2 Page {n}/144\n{b}" for n, b in enumerate(bodies, 1)
    ]
    lines, _ = chunk.clean_pages(pages)
    assert [ln.text for ln in lines] == bodies


def test_margin_line_numbers_are_stripped():
    page = [
        "This guidance represents FDA thinking. 7",
        "It does not bind FDA. 8",
        "Contact staff. 9",
    ]
    assert chunk.strip_margin_line_numbers(page) == [
        "This guidance represents FDA thinking.",
        "It does not bind FDA.",
        "Contact staff.",
    ]


def test_numbers_in_normal_text_are_kept():
    page = ["Reports should be submitted within 15", "days of receipt.", "See section 4."]
    assert chunk.strip_margin_line_numbers(page) == page


def test_table_of_contents_page_is_dropped():
    toc = "\n".join(f"{i}. SECTION TITLE ................ {i + 2}" for i in range(1, 8))
    lines, stats = chunk.clean_pages([toc, "1. INTRODUCTION\nReal text."])
    assert stats["toc_pages"] == 1
    assert [ln.page for ln in lines] == [2, 2]


def test_hyphenated_words_are_joined():
    def words(*texts):
        return [w for w, _ in chunk.tokenize([Line(t, 1) for t in texts])]

    assert words("a life-", "threatening event") == ["a", "life-threatening", "event"]
    assert words("Part 11 and", "Annex 11") == ["Part", "11", "and", "Annex", "11"]


# --- Section detection -------------------------------------------------------------------
def test_numeric_sections_and_headings():
    assert chunk.detect_marker("4.2 Validation documentation should include records.", 4) == (
        "4.2",
        False,
    )
    assert chunk.detect_marker("2. Personnel", 1) == ("2", True)


def test_cfr_reference_is_not_a_section():
    assert chunk.detect_marker("21 CFR Part 11 applies to records.", 3) is None


def test_numbered_list_inside_a_section_is_not_a_new_section():
    # We are in section 5; a list item "3." does not continue the numbering.
    assert chunk.detect_marker("3. The sponsor should document the decision.", 5) is None


def test_numbering_restart_accepted_only_on_heading_line():
    assert chunk.detect_marker("1. INSTITUTIONAL REVIEW BOARD", 11) == ("1", True)
    assert chunk.detect_marker("1. Clinical trials should be conducted ethically.", 11) is None
    # A title-case heading may restart at 1 only if "1.1" follows.
    assert chunk.detect_marker("1. Scope of the annex", 5, True, ["1.1 This annex applies"]) == (
        "1",
        True,
    )
    assert chunk.detect_marker("1. Scope of the annex", 5, True, ["Some text."]) is None


def test_gvp_fda_markers():
    assert chunk.detect_marker("VI.C.1.2.1. Non-interventional studies", None)[0] == "VI.C.1.2.1"
    assert chunk.detect_marker("Q12. Are audit trails required?", None)[0] == "Q12"
    assert chunk.detect_marker("II. BACKGROUND", None) == ("II", True)
    assert chunk.detect_marker("A. Electronic Records", None) == ("A", True)
    # A capital letter followed by a long sentence is not a heading.
    long_sentence = "A. Smith reported " + "many words " * 15 + "in the study."
    assert chunk.detect_marker(long_sentence, None) is None


def test_blocks_carry_section_heading_and_pages():
    lines = [
        Line("4. Validation", 3),
        Line("4.1 The validation documentation should cover the life cycle.", 3),
        Line("More text on the next page.", 4),
        Line("5. Data", 4),
        Line("Data should be secured.", 4),
    ]
    blocks = chunk.split_into_blocks(lines)
    assert [b.section for b in blocks] == ["4", "4.1", "5"]
    assert blocks[1].heading == "4. Validation"  # nearest heading is inherited
    assert (blocks[1].page_start, blocks[1].page_end) == (3, 4)


def test_annex_restarts_numbering_and_sets_part():
    lines = lines_of(
        "II. PRINCIPLES OF ICH GCP",
        "11. Roles should be clear.",
        "III. ANNEX 1",
        "1. INSTITUTIONAL REVIEW BOARD",
        "1.1 The IRB should safeguard participants.",
    )
    blocks = chunk.split_into_blocks(lines)
    assert blocks[-1].part == "Annex 1"
    assert blocks[-1].section == "1.1"


def test_cross_reference_does_not_change_part():
    assert chunk.PART_LINE.match("Annex 1, Sections 3.6.6, 3.11.4.5.2(b) and") is None
    assert chunk.PART_LINE.match("Annex 2 Computerised systems validation")
    assert chunk.PART_LINE.match("ANNEX I: QUALITY RISK MANAGEMENT METHODS AND TOOLS")


# --- Chunking ----------------------------------------------------------------------------
def make_block(section: str, n_words: int, page: int = 1, part: str = "") -> Block:
    # Sentences of 12 words, each word starting with a capital so sentence splitting applies.
    text = " ".join(
        f"W{section}_{i}." if i % 12 == 11 else f"W{section}_{i}" for i in range(n_words)
    )
    return Block(part=part, section=section, heading=f"{section} Heading", lines=[Line(text, page)])


def test_small_blocks_of_same_section_are_packed():
    chunks = chunk.make_chunks([make_block("4.1", 50), make_block("4.2", 60)], max_words=300)
    assert len(chunks) == 1
    assert chunks[0]["section"] == "4.1–4.2"
    assert chunks[0]["n_words"] == 110


def test_different_top_level_sections_are_not_packed():
    chunks = chunk.make_chunks([make_block("4.1", 50), make_block("5.1", 50)], max_words=300)
    assert [c["section"] for c in chunks] == ["4.1", "5.1"]


def test_long_block_is_split_with_overlap_and_limit():
    chunks = chunk.make_chunks([make_block("3", 700)], max_words=300, overlap=50)
    assert len(chunks) >= 3
    assert all(c["n_words"] <= 300 for c in chunks)
    first_words = chunks[0]["text"].split()
    second_words = chunks[1]["text"].split()
    assert first_words[-50:] == second_words[:50]  # the last 50 words are repeated as context
    assert all(c["section"] == "3" for c in chunks)


def test_no_text_is_lost_without_overlap():
    block = make_block("3", 650)
    tokens = [(w, 1) for w in block.text.split()]
    pieces = chunk.split_tokens(tokens, max_words=300, overlap=0)
    assert [t for piece in pieces for t in piece] == tokens


def test_chunk_metadata_and_ids(tmp_path, monkeypatch):
    body = " ".join(["Sponsors should document every decision in the trial master file."] * 8)
    pages = [f"1. Scope\n{body}", f"2. Definitions\n{body}"]  # 2 sections of ~80 words
    monkeypatch.setattr(chunk, "extract_pages", lambda path: pages)
    meta = {
        "doc_id": "test_doc", "topic": "gcp", "issuer": "ICH", "title": "Test", "version": "v1",
        "status": "final", "source_url": "https://example.org/t.pdf", "sha256": "abc",
    }  # fmt: skip
    chunks, stats = chunk.chunk_document(tmp_path / "unused.pdf", meta)
    assert [c["chunk_id"] for c in chunks] == ["test_doc::0000", "test_doc::0001"]
    assert [c["page_start"] for c in chunks] == [1, 2]
    assert chunks[0]["doc_sha256"] == "abc" and chunks[0]["topic"] == "gcp"
    assert stats["pages"] == 2 and stats["sections_detected"] == 2


# --- Rules added in chunker 1.1 (after inspecting the first data quality report) ---------
def test_pieces_of_a_long_section_get_their_own_pages():
    """A section over several pages is split; each piece must cite only its own pages."""
    lines = [Line("3. Monitoring", 1)]
    for page in range(1, 6):  # 5 pages x 120 words
        lines += [Line(f"Sentence {page}_{i} about monitoring visits.", page) for i in range(24)]
    chunks = chunk.make_chunks(chunk.split_into_blocks(lines))
    assert len(chunks) >= 2
    assert chunks[0]["page_start"] == 1 and chunks[0]["page_end"] < 5
    assert chunks[-1]["page_end"] == 5 and chunks[-1]["page_start"] > 1
    assert all(c["page_end"] - c["page_start"] <= 3 for c in chunks)


def test_heading_alone_is_merged_with_next_section():
    heading = Block(
        part="", section="III", heading="III. STANDARDS", lines=[Line("III. STANDARDS", 6)]
    )
    body = make_block("A", 120, page=6)
    chunks = chunk.make_chunks([heading, body], max_words=300)
    assert len(chunks) == 1
    assert chunks[0]["text"].startswith("III. STANDARDS")
    assert chunks[0]["section"] == "III–A"


def test_heading_is_kept_with_long_section():
    heading = Block(part="", section="4", heading="4. Validation", lines=[Line("4. Validation", 2)])
    chunks = chunk.make_chunks([heading, make_block("4.1", 700, page=2)], max_words=300)
    assert chunks[0]["text"].startswith("4. Validation")
    assert all(c["n_words"] <= 300 for c in chunks)


def test_letter_numeric_markers():
    assert chunk.detect_marker("A.3.4. Considerations for Constructing an Estimand", None) == (
        "A.3.4",
        True,
    )
    assert chunk.detect_marker("A2.1 General principles", None) == ("A2.1", True)
    assert chunk.detect_marker("B12 levels were measured in all patients.", None) is None


def test_line_ending_with_stopword_is_not_a_heading():
    assert not chunk.is_heading_like(
        "Reviewing completed batch production and laboratory records of"
    )
    assert chunk.is_heading_like("Personnel Qualifications")


def test_numbered_list_after_subsection_needs_lookahead():
    # In Q7, inside section 2.2, a list item "3. ..." is not section 3 (no "3.1" follows).
    list_item = "3. Reviewing completed batch production records before release;"
    assert chunk.detect_marker(list_item, 2, True, ["4. Approving changes;", "5. Other"]) is None
    # In E6(R3), principle "2. ..." after "1.3" is a real section: "2.1" follows.
    principle = "2. Informed consent is an integral feature of the ethical conduct of a trial."
    assert chunk.detect_marker(principle, 1, True, ["", "2.1 Freely given consent"]) == ("2", False)


def test_appendix_with_letter_starts_a_part():
    assert chunk.PART_LINE.match("Appendix A. INVESTIGATOR’S BROCHURE")
    assert chunk.PART_LINE.match("Annex 1, Sections 3.6.6") is None


def test_q7_numbered_list_does_not_hijack_sections():
    """Regression test for chunker 1.1: a list 1-15 inside Q7 section 2.22 was taken for
    sections 1-15, and the real sections 3-14 were then rejected."""
    texts = [
        "2.22 The main responsibilities of the quality unit should not be delegated.",
        "1. Releasing or rejecting all APIs. Releasing or rejecting intermediates for use",
        "outside the control of the manufacturing company;",
        "2. Establishing a system to release or reject raw materials, intermediates,",
        "packaging, and labelling materials;",
        "3. Reviewing completed batch production and laboratory control records of",
        "critical process steps before release of the API for distribution;",
        "4. Making sure that critical deviations are investigated and resolved;",
        "2.3 Responsibility for Production Activities",
        "1. Preparing, reviewing, approving and distributing the instructions for the",
        "production of intermediates or APIs according to written procedures;",
        "2. Producing APIs and, when appropriate, intermediates according to pre-",
        "approved instructions;",
        "3. Reviewing all production batch records and ensuring that these are completed",
        "and signed;",
        "3. PERSONNEL",
        "3.1 Personnel Qualifications",
        "3.10 There should be an adequate number of personnel.",
        "4. BUILDINGS AND FACILITIES",
        "4.1 Design and Construction",
    ]
    blocks = chunk.split_into_blocks([Line(t, 10) for t in texts])
    assert [b.section for b in blocks] == ["2.22", "2.3", "3", "3.1", "3.10", "4", "4.1"]


def test_sentence_inside_line_is_not_a_heading():
    assert not chunk.is_heading_like(
        "Releasing or rejecting all APIs. Releasing intermediates for use"
    )
