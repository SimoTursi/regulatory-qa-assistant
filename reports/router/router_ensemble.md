# Question router · Combined router (average of TF-IDF and embeddings probabilities) (step 5c)

Dataset: 547 questions from 34 groups (documents, or out-of-scope categories) · 4-fold grouped cross-validation, seed 42 · commit `7b564d6-dirty`.

![headline](figures/router_ensemble_headline.png)

## Grid (same folds; best kept)

| Settings | Macro-F1 | Accuracy |
|---|---|---|
| {"weight": 0.5} | 0.726 | 0.722 |

Kept: `{'weight': 0.5}`. Choosing on the same folds flatters it slightly.

## Cross-validated results (documents never seen in training)

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Majority class (floor) | 0.107 | 0.17 |
| Combined router (average of TF-IDF and embeddings probabilities) | 0.726 | 0.722 |

In plain words: for 395 of 547 questions the router picked the topic of the document that holds the answer, without having seen that document in training. Out-of-scope questions recognised: 49 of 60; in-scope questions wrongly flagged as out of scope: 11 of 487.

![per class](figures/router_ensemble_per_class.png)

| Label | Precision | Recall | F1 | Questions |
|---|---|---|---|---|
| csv_di | 0.559 | 0.674 | 0.611 | 92 |
| gcp | 0.74 | 0.778 | 0.759 | 99 |
| gmp | 0.667 | 0.51 | 0.578 | 98 |
| pv | 0.782 | 0.79 | 0.786 | 100 |
| submissions | 0.812 | 0.796 | 0.804 | 98 |
| out_of_scope | 0.817 | 0.817 | 0.817 | 60 |

Confusion matrix (rows: true label, columns: predicted):

![confusion](figures/router_ensemble_confusion.png)

| true \ pred | csv_di | gcp | gmp | pv | submissions | out_of_scope |
|---|---|---|---|---|---|---|
| csv_di | 62 | 12 | 12 | 4 | 0 | 2 |
| gcp | 6 | 77 | 3 | 7 | 6 | 0 |
| gmp | 32 | 3 | 50 | 0 | 5 | 8 |
| pv | 8 | 6 | 2 | 79 | 4 | 1 |
| submissions | 1 | 5 | 4 | 10 | 78 | 0 |
| out_of_scope | 2 | 1 | 4 | 1 | 3 | 49 |

Accuracy by question style: {"handwritten": 0.817, "short": 0.679, "situation": 0.741}


## External check: gold dev and unanswerable questions

Model trained on the whole router set. Scored questions: 47 · macro-F1 0.819 · accuracy 0.83 (39 of 47).

Wrong on: csv-07 (csv_di -> gcp), csv-08 (csv_di -> gcp), gmp-04 (gmp -> out_of_scope), gmp-06 (gmp -> csv_di), spec-02 (gcp -> csv_di), spec-07 (gcp -> csv_di), spec-10 (gmp -> out_of_scope), oos-01 (out_of_scope -> submissions)

Not scored (no single right label): nic-01 -> pv, nic-02 -> csv_di, nic-03 -> out_of_scope, nic-04 -> gcp, nic-05 -> out_of_scope, nic-06 -> gcp, dec-01 -> csv_di, dec-02 -> pv, dec-03 -> gcp

## Confidence (useful for the soft filter in step 5d)

![confidence](figures/router_ensemble_confidence.png)

## Errors (cross-validation, most confident first)

| qid | true | predicted | confidence | question |
|---|---|---|---|---|
| hq-0469 | gmp | csv_di | 0.54 | What counts as a valid electronic signature on batch records? |
| hq-0028 | gmp | csv_di | 0.52 | We're moving our SOP library to an electronic system while some batch records stay on paper. Do we need to spell out how master documents, official copies and records relate across both, and how record integrity is kept through the full retention period? |
| hq-0085 | csv_di | gcp | 0.52 | Does the trial site's IT system fall under sponsor obligations too? |
| hq-0032 | gmp | csv_di | 0.48 | We're cleaning up our archive and want to retire old stability raw data that a newer full dataset has replaced. What justification must we document, and how does retention of the batch records affect how long the validation raw data has to stay? |
| hq-0215 | submissions | pv | 0.47 | Can we file a CBE for a new adverse reaction if it's already PLR-formatted? |
| hq-0062 | submissions | pv | 0.47 | We have a safety signal from post-marketing reports for a reaction never seen in our trials, which roughly 3,600 patients were exposed to. How do we pick the frequency category for the labeling, and do we need to state the number of reports? |
| hq-0096 | csv_di | gcp | 0.45 | We're setting up a trial where investigators enter outcome assessments in a web portal, and the study is blinded. Do the access controls need special handling, and how should we think about the user roles that will be logging in to enter these assessments? |
| hq-0263 | pv | gcp | 0.44 | When can we avoid unblinding for a single patient's serious event in a trial? |
| hq-0391 | submissions | gcp | 0.44 | What were the primary endpoints in the hypertension efficacy trials? |
| hq-0087 | csv_di | gcp | 0.44 | Do we need a register of where trial data physically and logically sits for each system? |
| hq-0253 | pv | submissions | 0.44 | Do we have to expedite serious adverse reactions that are already listed in the label? |
| hq-0030 | gmp | csv_di | 0.43 | We're switching our batch record system to electronic and need to confirm how long records must be retained after expiry or QP certification, and whether investigational batches follow a different rule. What's the retention period for each? |
| hq-0176 | csv_di | gcp | 0.41 | We're rolling out a smartwatch step counter in a Phase 3 study and worry participants might let family members use it or log in on each other's phones. What safeguards and participant instructions should we put in place so the data is traceable to the correct person? |
| hq-0243 | gcp | gmp | 0.40 | What should monitoring records contain for an inspection? |
| hq-0489 | gmp | out_of_scope | 0.39 | What are the seven steps of HACCP? |
| hq-0216 | submissions | pv | 0.39 | We're updating a PLR label with a new safety signal in our product's adverse reactions section, but the team is debating whether it belongs in the highlights summary. Does adding it there force a prior approval supplement, or can it still go through as a CBE, and who do we need to notify before submitting? |
| hq-0235 | gcp | csv_di | 0.39 | Can centralized data review catch missing entries and protocol deviations sooner than site visits alone? |
| hq-0086 | csv_di | gcp | 0.39 | I'm reviewing a vendor contract for an eCOA platform used by our sites. The vendor is hosting trial data, so does the guidance's responsibility for sponsors and investigators extend to them, and what about the institution running the system? |
| hq-0150 | csv_di | gcp | 0.38 | We're planning to use an AI model to sort trial participants into low and high risk for a serious drug reaction, so we can skip inpatient monitoring for the low group. How should we define its role and scope in the context of use write-up, and do we need to state whether clinical or animal data will be used alongside its output? |
| hq-0061 | submissions | pv | 0.38 | Can we list a side effect as frequency unknown if it only came from spontaneous reports? |
