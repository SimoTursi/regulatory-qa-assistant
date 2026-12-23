"""Exercise 01 · BM25 keyword search, step by step.

Run:  .venv/bin/python exercises/01_bm25_basics.py

BM25 ranks documents for a query by adding up, for every query word found in a document:

    IDF(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_length / avg_length))

- IDF (inverse document frequency): rare words weigh more than common ones.
  "audit" in a corpus about clinical trials is more informative than "trial".
- tf (term frequency): how often the word appears in the document, with diminishing
  returns controlled by k1 (the 10th repetition adds much less than the 1st).
- b: length normalisation. With b=1 long documents are penalised fully, with b=0 not at all.

Try to predict each result before running the script.
"""

from rank_bm25 import BM25Okapi

from regqa.retrieve import tokenize

corpus = [
    "Computerised systems should have an audit trail of all GMP-relevant changes and deletions.",
    "Informed consent should be obtained from every participant before the trial.",
    "Serious ICSRs are submitted within 15 days and non-serious ICSRs within 90 days.",
    "The trial master file contains the essential records of the trial.",
    "Audit audit audit audit audit: a document that repeats one word many times.",
]
tokens = [tokenize(doc) for doc in corpus]


def show(query: str, index: BM25Okapi, label: str = "") -> None:
    scores = index.get_scores(tokenize(query))
    ranked = sorted(zip(scores, corpus, strict=True), reverse=True)
    print(f"\nQuery: {query!r} {label}")
    for score, doc in ranked[:3]:
        print(f"  {score:6.3f}  {doc[:70]}")


# --- 1. The basic ranking ------------------------------------------------------------------
index = BM25Okapi(tokens)  # default k1=1.5, b=0.75
show("audit trail for GMP changes", index)
# Expected: the Annex 11-like sentence first. It matches "audit", "trail", "gmp", "changes".

# --- 2. IDF: rare words matter more ----------------------------------------------------------
show("trial", index)
show("ICSRs", index)
# "trial" appears in several documents, so its IDF is low (rank_bm25 can even give a small
# floor value to very common words). "icsrs" appears in one document: high IDF, clear winner.

# --- 3. k1: diminishing returns for repeated words ------------------------------------------
show("audit", BM25Okapi(tokens, k1=1.5), "(k1=1.5)")
show("audit", BM25Okapi(tokens, k1=0.1), "(k1=0.1)")
# With a small k1, repeating "audit" five times barely helps: tf saturates almost at once.
# Question: which document wins with k1=0.1, and why does the margin change?

# --- 4. No synonyms: the main weakness of keyword search ---------------------------------------
show("permission from patients before the study", index)
# The consent sentence uses "consent", "participant", "trial", not "permission", "patients",
# "study". BM25 still ranks it first, but only because of the generic word "before": no word
# that carries the meaning matches. In this 5-sentence corpus that is luck; among 1,378 real
# chunks "before" appears in hundreds of passages. Matching meaning instead of words is what
# embeddings (step 3b) address.
# Try: replace "before" with "prior to" and run again.

# --- Your turn ------------------------------------------------------------------------------------
# 1. Add a sixth document and a query that should find it. Does it rank first?
# 2. Set b=0 and b=1 on query "audit": how do the scores of the long and short documents change?
# 3. Write a query a regulatory specialist might ask about record retention. Which words in your
#    query actually help BM25, and which are ignored as stopwords?
