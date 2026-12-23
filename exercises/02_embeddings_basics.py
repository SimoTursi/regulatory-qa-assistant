"""Exercise 02 · Sentence embeddings and semantic search, step by step.

Run:  .venv/bin/python exercises/02_embeddings_basics.py
(The first run downloads BAAI/bge-small-en-v1.5, about 130 MB, into ~/.cache/huggingface.
The script uses about 1 GB of RAM while it runs.)

An embedding model turns a text into a fixed-length vector (384 numbers for bge-small).
It was trained so that texts with similar meaning get vectors pointing in similar directions.
We compare two vectors with cosine similarity:

    cos(a, b) = (a . b) / (|a| * |b|)       1 = same direction, 0 = unrelated

If the vectors are normalised to length 1 (normalize_embeddings=True), cosine similarity is
just the dot product a . b. That is why regqa.embed stores normalised vectors: searching
1,378 chunks is one matrix-vector product.

Try to predict each result before running the script. The exact numbers depend on the model
version; look at the *order* of the similarities, not the third decimal.
"""

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from regqa.retrieve import tokenize

model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")


def embed(texts: list[str]) -> np.ndarray:
    return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def similarity_table(anchor: str, others: list[str]) -> None:
    vectors = embed([anchor, *others])
    print(f"\nAnchor: {anchor!r}")
    for text, vec in zip(others, vectors[1:], strict=True):
        print(f"  {float(vectors[0] @ vec):.3f}  {text}")


# --- 1. What an embedding looks like ---------------------------------------------------------
vec = embed(["Audit trails must record all GMP-relevant changes."])[0]
print(f"Shape: {vec.shape}, length (norm): {np.linalg.norm(vec):.3f}")
print(f"First 5 numbers: {np.round(vec[:5], 3)}")
# Expected: shape (384,) and norm 1.000. The single numbers mean nothing on their own: only
# the direction of the whole vector, compared with other vectors, carries meaning.

# --- 2. Synonyms and paraphrases: the BM25 blind spot ------------------------------------------
similarity_table(
    "How long do we have to keep batch records?",
    [
        "Batch production records should be retained for at least 1 year after expiry.",  # synonym
        "Informed consent should be obtained from every participant.",  # other topic
        "Batch records batch records batch records.",  # same words, no answer
    ],
)
# Expected: the "retained" sentence scores clearly above the consent sentence, although it
# shares only "batch records" with the question. Watch the third line: word repetition still
# gives a fairly high similarity. Embeddings measure "aboutness", not "answers the question".

# --- 3. Acronyms -------------------------------------------------------------------------------
similarity_table(
    "What makes an individual case safety report valid?",
    [
        "A valid ICSR requires an identifiable patient, a reporter, a suspected drug and a reaction.",
        "A valid batch record requires the signature of the qualified person.",
    ],
)
# The model has seen "ICSR" only if it appeared in its training data. Check whether it links
# the acronym to the spelled-out form here. This is one of the failures of BM25 (pv-02, pv-04).

# --- 4. A mini search: BM25 vs embeddings on the same passages ------------------------------
passages = [
    "Records should be retained for at least 1 year after the expiry date of the batch.",
    "Monitoring may include remote and secure, direct read-only access to source records.",
    "The investigator may delegate trial-related activities to qualified site staff.",
    "Serious ICSRs are submitted within 15 days of receipt.",
    "Electronic records may be signed electronically.",
]
questions = [
    "How long must we keep the paperwork?",
    "Can the CRO check source documents from home?",
    "Can the investigator hand off tasks to the study team?",
]
bm25 = BM25Okapi([tokenize(p) for p in passages])
passage_vectors = embed(passages)

for q in questions:
    bm25_best = int(np.argmax(bm25.get_scores(tokenize(q))))
    bm25_top = bm25.get_scores(tokenize(q)).max()
    emb_scores = passage_vectors @ embed([q])[0]
    emb_best = int(np.argmax(emb_scores))
    print(f"\nQ: {q}")
    print(f"  BM25       (score {bm25_top:.2f}): {passages[bm25_best][:70]}")
    print(f"  embeddings (cos   {emb_scores[emb_best]:.2f}): {passages[emb_best][:70]}")
# These questions use the specialist's words, not the document's (like spec-02 and spec-07).
# When BM25's best score is 0, no word matches and its "best" is just the first passage.
# Observed on the first run: BM25 gets questions 2 and 3 right thanks to "source" and
# "investigator", which are rare in these 5 passages. In the real corpus "investigator"
# appears in hundreds of chunks, so its IDF is low and BM25 misses spec-07. Toy corpora can
# make a method look better than it is: IDF depends on the whole collection.
# Embeddings (here without the query instruction) pick the e-signature passage for
# question 2: same broad topic ("records"), wrong answer.

# --- 5. The query instruction of BGE models -------------------------------------------------
# BGE v1.5 was trained with an instruction in front of *questions* (not passages). It tells the
# model "this is a search query, find passages that answer it". regqa.embed adds it.
instruction = "Represent this sentence for searching relevant passages: "
q = "Can the CRO check source documents from home?"
plain = passage_vectors @ embed([q])[0]
instructed = passage_vectors @ embed([instruction + q])[0]
print("\nWith vs without the query instruction (cosine to each passage):")
for p, a, b in zip(passages, plain, instructed, strict=True):
    print(f"  {a:.3f} -> {b:.3f}  {p[:60]}")
# The model card says the instruction is optional for v1.5. Observed on the first run: all
# similarities drop a little, but the order changes: without the instruction the e-signature
# passage is first, with it the remote-monitoring passage (the right one) is first. Absolute
# values matter less than the ranking. On the gold set we can measure it properly.

# --- 6. A known weakness: negation ----------------------------------------------------------
similarity_table(
    "Paper printouts may replace the electronic original.",
    [
        "Paper printouts may not replace the electronic original.",
        "Chromatography data should be reviewed by a second analyst.",
    ],
)
# Expected: the negated sentence is *very* similar (same topic, almost the same words), even
# though it says the opposite. Retrieval only needs to find the right topic; deciding what the
# passage actually says is the job of the language model (step 4) and, finally, of the human.

# --- Try it yourself ----------------------------------------------------------------------------
# 1. Add a question in Italian to section 4 ("Per quanto tempo dobbiamo conservare i
#    documenti?"). bge-small-en is an English model: what happens? (multilingual-e5-small
#    would handle it; our documents and users are in English, so we keep bge-small.)
# 2. Add the passage "The applicant should keep the dossier up to date." Does it compete with
#    the retention passage for "How long must we keep the paperwork?"
# 3. Replace "hand off tasks" with "delegate tasks" in section 4: does BM25 now win too?
