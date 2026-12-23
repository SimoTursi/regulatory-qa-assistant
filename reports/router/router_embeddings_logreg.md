# Question router · Embeddings (bge-small) + logistic regression (step 5c)

Dataset: 547 questions from 34 groups (documents, or out-of-scope categories) · 4-fold grouped cross-validation, seed 42 · commit `7b564d6-dirty`.

![headline](figures/router_embeddings_logreg_headline.png)

## Grid (same folds; best kept)

| Settings | Macro-F1 | Accuracy |
|---|---|---|
| {"C": 0.5} | 0.718 | 0.709 |
| {"C": 2.0} | 0.735 | 0.726 |
| {"C": 8.0} | 0.729 | 0.72 |
| {"C": 32.0} | 0.725 | 0.717 |

Kept: `{'C': 2.0}`. Choosing on the same folds flatters it slightly.

## Cross-validated results (documents never seen in training)

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Majority class (floor) | 0.107 | 0.17 |
| Embeddings (bge-small) + logistic regression | 0.735 | 0.726 |

In plain words: for 397 of 547 questions the router picked the topic of the document that holds the answer, without having seen that document in training. Out-of-scope questions recognised: 51 of 60; in-scope questions wrongly flagged as out of scope: 6 of 487.

![per class](figures/router_embeddings_logreg_per_class.png)

| Label | Precision | Recall | F1 | Questions |
|---|---|---|---|---|
| csv_di | 0.544 | 0.674 | 0.602 | 92 |
| gcp | 0.718 | 0.747 | 0.733 | 99 |
| gmp | 0.701 | 0.551 | 0.617 | 98 |
| pv | 0.792 | 0.76 | 0.776 | 100 |
| submissions | 0.8 | 0.816 | 0.808 | 98 |
| out_of_scope | 0.895 | 0.85 | 0.872 | 60 |

Confusion matrix (rows: true label, columns: predicted):

![confusion](figures/router_embeddings_logreg_confusion.png)

| true \ pred | csv_di | gcp | gmp | pv | submissions | out_of_scope |
|---|---|---|---|---|---|---|
| csv_di | 62 | 12 | 11 | 5 | 1 | 1 |
| gcp | 8 | 74 | 3 | 7 | 7 | 0 |
| gmp | 30 | 3 | 54 | 0 | 6 | 5 |
| pv | 12 | 6 | 2 | 76 | 4 | 0 |
| submissions | 1 | 7 | 3 | 7 | 80 | 0 |
| out_of_scope | 1 | 1 | 4 | 1 | 2 | 51 |

Accuracy by question style: {"handwritten": 0.85, "short": 0.692, "situation": 0.729}


## External check: gold dev and unanswerable questions

Model trained on the whole router set. Scored questions: 47 · macro-F1 0.783 · accuracy 0.787 (37 of 47).

Wrong on: csv-05 (csv_di -> pv), csv-07 (csv_di -> gcp), csv-08 (csv_di -> gcp), gmp-04 (gmp -> out_of_scope), gmp-06 (gmp -> csv_di), spec-02 (gcp -> csv_di), spec-05 (csv_di -> submissions), spec-07 (gcp -> csv_di), spec-10 (gmp -> out_of_scope), oos-01 (out_of_scope -> submissions)

Not scored (no single right label): nic-01 -> pv, nic-02 -> csv_di, nic-03 -> out_of_scope, nic-04 -> gcp, nic-05 -> out_of_scope, nic-06 -> gcp, dec-01 -> csv_di, dec-02 -> pv, dec-03 -> csv_di

## Confidence (useful for the soft filter in step 5d)

![confidence](figures/router_embeddings_logreg_confidence.png)

## Errors (cross-validation, most confident first)

| qid | true | predicted | confidence | question |
|---|---|---|---|---|
| hq-0469 | gmp | csv_di | 0.76 | What counts as a valid electronic signature on batch records? |
| hq-0028 | gmp | csv_di | 0.71 | We're moving our SOP library to an electronic system while some batch records stay on paper. Do we need to spell out how master documents, official copies and records relate across both, and how record integrity is kept through the full retention period? |
| hq-0032 | gmp | csv_di | 0.69 | We're cleaning up our archive and want to retire old stability raw data that a newer full dataset has replaced. What justification must we document, and how does retention of the batch records affect how long the validation raw data has to stay? |
| hq-0391 | submissions | gcp | 0.68 | What were the primary endpoints in the hypertension efficacy trials? |
| hq-0096 | csv_di | gcp | 0.65 | We're setting up a trial where investigators enter outcome assessments in a web portal, and the study is blinded. Do the access controls need special handling, and how should we think about the user roles that will be logging in to enter these assessments? |
| hq-0062 | submissions | pv | 0.63 | We have a safety signal from post-marketing reports for a reaction never seen in our trials, which roughly 3,600 patients were exposed to. How do we pick the frequency category for the labeling, and do we need to state the number of reports? |
| hq-0085 | csv_di | gcp | 0.61 | Does the trial site's IT system fall under sponsor obligations too? |
| hq-0263 | pv | gcp | 0.61 | When can we avoid unblinding for a single patient's serious event in a trial? |
| hq-0215 | submissions | pv | 0.60 | Can we file a CBE for a new adverse reaction if it's already PLR-formatted? |
| hq-0030 | gmp | csv_di | 0.60 | We're switching our batch record system to electronic and need to confirm how long records must be retained after expiry or QP certification, and whether investigational batches follow a different rule. What's the retention period for each? |
| hq-0235 | gcp | csv_di | 0.59 | Can centralized data review catch missing entries and protocol deviations sooner than site visits alone? |
| hq-0489 | gmp | out_of_scope | 0.59 | What are the seven steps of HACCP? |
| hq-0176 | csv_di | gcp | 0.58 | We're rolling out a smartwatch step counter in a Phase 3 study and worry participants might let family members use it or log in on each other's phones. What safeguards and participant instructions should we put in place so the data is traceable to the correct person? |
| hq-0061 | submissions | pv | 0.57 | Can we list a side effect as frequency unknown if it only came from spontaneous reports? |
| hq-0087 | csv_di | gcp | 0.56 | Do we need a register of where trial data physically and logically sits for each system? |
| oq-058 | out_of_scope | gmp | 0.56 | Who is responsible for ordering printer paper on our floor? |
| hq-0395 | submissions | gcp | 0.55 | Where do placebo-controlled trials go in the CTD clinical section, early or late? |
| hq-0099 | pv | csv_di | 0.54 | Who confirms signals for a centrally authorised product in EU signal management? |
| hq-0031 | gmp | csv_di | 0.54 | How long must raw data behind process validation be kept? |
| hq-0253 | pv | submissions | 0.53 | Do we have to expedite serious adverse reactions that are already listed in the label? |
