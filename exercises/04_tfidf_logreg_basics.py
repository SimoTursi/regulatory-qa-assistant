"""Exercise 04 · TF-IDF + logistic regression, and why the split must be grouped.

Run:  .venv/bin/python exercises/04_tfidf_logreg_basics.py
No API, no download, runs in a second.

What you will see:
1. TF-IDF turns each sentence into a vector of word weights.
2. Logistic regression learns one weight per word and per class, then gives probabilities.
3. The weights explain the decision (which words pushed towards which class).
4. A random split can make a model look better than it is when similar sentences (here: from
   the same document) land in both training and test. A grouped split prevents that.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline

# --- 1. TF-IDF ------------------------------------------------------------------------------
# TF  (term frequency): how often a word appears in this sentence.
# IDF (inverse document frequency): words that appear in few sentences get a higher weight;
#     words found everywhere ("the", "what") get a low one.
sentences = [
    "How long must audit trails be kept?",
    "Who reviews the audit trail of the system?",
    "When must informed consent be obtained?",
    "Who signs the informed consent form?",
]
vec = TfidfVectorizer(stop_words="english")
X = vec.fit_transform(sentences)
print("1) TF-IDF vocabulary:", list(vec.get_feature_names_out()))
print(pd.DataFrame(X.toarray(), columns=vec.get_feature_names_out()).round(2).to_string())
# Expect: "audit" and "trail(s)" weigh on rows 0-1, "consent" and "informed" on rows 2-3.
# Each row is normalised to length 1, so short and long sentences are comparable.
# Note "trail" and "trails" are different columns: TF-IDF does not know they are the same word.
# That is one reason embeddings (step 5c) may do better on paraphrased questions.

# --- 2. Logistic regression -----------------------------------------------------------------
# For each class it computes  score = sum(weight[word] * tfidf[word]) + bias,  then turns the
# scores into probabilities that add up to 1 (softmax). Training finds the weights that give
# the right class a high probability on the training sentences.
labels = ["csv_di", "csv_di", "gcp", "gcp"]
clf = LogisticRegression(C=10).fit(X, labels)
new = ["Do we keep the audit trail after the study?"]
proba = clf.predict_proba(vec.transform(new))[0]
print("\n2) New question:", new[0])
print(
    "   probabilities:",
    {str(c): round(float(p), 2) for c, p in zip(clf.classes_, proba, strict=True)},
)
# Observed: csv_di 0.83, gcp 0.17: "audit" and "trail" were seen only in csv_di sentences.
# "study" is not in the vocabulary (never seen in training), so it is simply ignored.

# --- 3. Reading the weights -------------------------------------------------------------------
# With two classes there is one weight vector: positive pushes to classes_[1], negative to [0].
weights = pd.Series(clf.coef_[0], index=vec.get_feature_names_out()).sort_values()
print(f"\n3) Weights (negative -> {clf.classes_[0]}, positive -> {clf.classes_[1]}):")
print(weights.round(2).to_string())
# This is why the router report lists "words the model relies on": if the top words were
# document names ("annex", "part 11"), the model would be cheating, not understanding topics.
# C controls how large the weights may grow: small C = simpler model, less over-fitting.

# --- 4. Random split vs grouped split -------------------------------------------------------
# Toy set: 6 "documents", 2 per topic. Each document has its own pet phrase that appears in all
# its questions (like a document's typical wording), plus a topic word that is weaker.
rng = np.random.default_rng(42)
rows = []
docs = {
    "doc_a": ("csv_di", "alpha"), "doc_b": ("csv_di", "bravo"),
    "doc_c": ("gcp", "charlie"), "doc_d": ("gcp", "delta"),
    "doc_e": ("pv", "echo"), "doc_f": ("pv", "foxtrot"),
}  # fmt: skip
topic_word = {"csv_di": "system", "gcp": "trial", "pv": "safety"}
filler = ["process", "record", "team", "review", "plan", "check", "report", "staff"]
for doc, (topic, pet) in docs.items():
    for _ in range(15):
        words = [pet, *rng.choice(filler, 3)]
        if rng.random() < 0.5:  # the topic word appears only in half of the questions
            words.append(topic_word[topic])
        rng.shuffle(words)
        rows.append({"text": " ".join(words), "label": topic, "doc": doc})
toy = pd.DataFrame(rows)

model = make_pipeline(TfidfVectorizer(), LogisticRegression(C=10, max_iter=1000))
random_pred = cross_val_predict(model, toy["text"], toy["label"], cv=KFold(5, shuffle=True,
                                random_state=0))  # fmt: skip
grouped_pred = cross_val_predict(
    model, toy["text"], toy["label"], groups=toy["doc"], cv=GroupKFold(3)
)
print("\n4) Accuracy with a random split :", round(accuracy_score(toy["label"], random_pred), 2))
print("   Accuracy with a grouped split:", round(accuracy_score(toy["label"], grouped_pred), 2))
# Observed: random split 1.0, grouped split 0.41 (chance with 3 classes is 0.33).
# Random split: every document's pet phrase is in training, so the model only has to recognise
# "alpha" -> csv_di. It memorised documents, it did not learn topics.
# Grouped split: the test documents' pet phrases were never seen; only the topic word helps,
# and it appears in half the questions. That lower number is the honest one: a real user's
# question does not come from a document the router was trained on.
# Our router (src/regqa/router.py) therefore uses StratifiedGroupKFold with group = doc_id.
