# Question router · TF-IDF + logistic regression (step 5b)

Dataset: 547 questions from 34 groups (documents, or out-of-scope categories) · 4-fold grouped cross-validation, seed 42 · commit `7b564d6-dirty`.

![headline](figures/router_tfidf_logreg_headline.png)

## Grid (same folds; best kept)

| Settings | Macro-F1 | Accuracy |
|---|---|---|
| {"ngram_range": [1, 1], "C": 0.5} | 0.676 | 0.675 |
| {"ngram_range": [1, 1], "C": 2.0} | 0.674 | 0.671 |
| {"ngram_range": [1, 1], "C": 8.0} | 0.669 | 0.665 |
| {"ngram_range": [1, 2], "C": 0.5} | 0.67 | 0.665 |
| {"ngram_range": [1, 2], "C": 2.0} | 0.667 | 0.662 |
| {"ngram_range": [1, 2], "C": 8.0} | 0.663 | 0.656 |

Kept: `{'ngram_range': (1, 1), 'C': 0.5}`. Choosing on the same folds flatters it slightly.

## Cross-validated results (documents never seen in training)

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Majority class (floor) | 0.107 | 0.17 |
| TF-IDF + logistic regression | 0.676 | 0.675 |

In plain words: for 369 of 547 questions the router picked the topic of the document that holds the answer, without having seen that document in training. Out-of-scope questions recognised: 46 of 60; in-scope questions wrongly flagged as out of scope: 24 of 487.

![per class](figures/router_tfidf_logreg_per_class.png)

| Label | Precision | Recall | F1 | Questions |
|---|---|---|---|---|
| csv_di | 0.592 | 0.663 | 0.626 | 92 |
| gcp | 0.694 | 0.687 | 0.69 | 99 |
| gmp | 0.638 | 0.612 | 0.625 | 98 |
| pv | 0.769 | 0.7 | 0.733 | 100 |
| submissions | 0.703 | 0.653 | 0.677 | 98 |
| out_of_scope | 0.657 | 0.767 | 0.708 | 60 |

Confusion matrix (rows: true label, columns: predicted):

![confusion](figures/router_tfidf_logreg_confusion.png)

| true \ pred | csv_di | gcp | gmp | pv | submissions | out_of_scope |
|---|---|---|---|---|---|---|
| csv_di | 61 | 13 | 12 | 2 | 1 | 3 |
| gcp | 10 | 68 | 6 | 3 | 8 | 4 |
| gmp | 21 | 4 | 60 | 0 | 7 | 6 |
| pv | 4 | 8 | 4 | 70 | 9 | 5 |
| submissions | 4 | 4 | 7 | 13 | 64 | 6 |
| out_of_scope | 3 | 1 | 5 | 3 | 2 | 46 |

Accuracy by question style: {"handwritten": 0.767, "short": 0.612, "situation": 0.713}

## Words the model relies on (final model, highest weights)

- csv_di: ai, model, data, lims, fda, batch, systems, rolling
- gcp: trial, monitoring, study, protocol, estimand, plan, drafting, site
- gmp: api, quality, risk, process, management, control, batch, product
- out_of_scope: copenhagen, company, meeting, laptop, danish, drink, job, denmark
- pv: case, signal, safety, adverse, report, patient, event, icsr
- submissions: section, label, module, smpc, sections, plr, drug, labeling

## External check: gold dev and unanswerable questions

Model trained on the whole router set. Scored questions: 47 · macro-F1 0.897 · accuracy 0.894 (42 of 47).

Wrong on: csv-08 (csv_di -> gcp), csv-10 (csv_di -> out_of_scope), gmp-06 (gmp -> csv_di), spec-02 (gcp -> csv_di), spec-10 (gmp -> out_of_scope)

Not scored (no single right label): nic-01 -> csv_di, nic-02 -> out_of_scope, nic-03 -> out_of_scope, nic-04 -> gcp, nic-05 -> out_of_scope, nic-06 -> out_of_scope, dec-01 -> csv_di, dec-02 -> submissions, dec-03 -> gcp

## Confidence (useful for the soft filter in step 5d)

![confidence](figures/router_tfidf_logreg_confidence.png)

## Errors (cross-validation, most confident first)

| qid | true | predicted | confidence | question |
|---|---|---|---|---|
| hq-0085 | csv_di | gcp | 0.42 | Does the trial site's IT system fall under sponsor obligations too? |
| oq-015 | out_of_scope | csv_di | 0.36 | What salary should I ask for as a junior data scientist? |
| hq-0215 | submissions | pv | 0.34 | Can we file a CBE for a new adverse reaction if it's already PLR-formatted? |
| hq-0253 | pv | submissions | 0.34 | Do we have to expedite serious adverse reactions that are already listed in the label? |
| hq-0028 | gmp | csv_di | 0.33 | We're moving our SOP library to an electronic system while some batch records stay on paper. Do we need to spell out how master documents, official copies and records relate across both, and how record integrity is kept through the full retention period? |
| hq-0087 | csv_di | gcp | 0.32 | Do we need a register of where trial data physically and logically sits for each system? |
| hq-0062 | submissions | pv | 0.32 | We have a safety signal from post-marketing reports for a reaction never seen in our trials, which roughly 3,600 patients were exposed to. How do we pick the frequency category for the labeling, and do we need to state the number of reports? |
| hq-0469 | gmp | csv_di | 0.32 | What counts as a valid electronic signature on batch records? |
| hq-0216 | submissions | pv | 0.31 | We're updating a PLR label with a new safety signal in our product's adverse reactions section, but the team is debating whether it belongs in the highlights summary. Does adding it there force a prior approval supplement, or can it still go through as a CBE, and who do we need to notify before submitting? |
| hq-0076 | csv_di | gcp | 0.30 | We're running a pivotal trial with an AI diagnostic tool and the sponsor wants to retrain it mid-study using newly collected patient images. Does the protocol need a regulator sign-off before we change the statistical analysis plan, and must the pipeline stay frozen until database lock? |
| hq-0091 | csv_di | pv | 0.30 | How should we validate moving safety reports into a new pharmacovigilance database? |
| hq-0040 | gmp | csv_di | 0.30 | We're setting up batch records for a new sterile injectable line and need to know what entries are mandatory for each batch, including operator initials, weighing details, and sign-off. Can you list them? |
| hq-0250 | pv | gcp | 0.29 | We're drafting our SUSAR reporting SOP for a Phase II trial and keep mixing up severity grading with seriousness criteria. Which one actually triggers expedited reporting to regulators, and how should we define it in the procedure? |
| hq-0205 | submissions | pv | 0.29 | Does a company homepage link satisfy the adverse reaction contact requirement in drug labeling? |
| hq-0167 | csv_di | gmp | 0.29 | Can electronic batch record entries auto-save each time, like writing on a paper batch record in real time? |
| hq-0148 | csv_di | gmp | 0.29 | We're building an AI model for a manufacturing process and need to know whether worked examples will walk through all the credibility steps or only the early ones. Which steps do the illustrations cover, and why do they not go further? |
| hq-0027 | gmp | csv_di | 0.29 | Do hybrid paper/electronic document systems need defined controls? |
| oq-032 | out_of_scope | submissions | 0.29 | Which information must appear on a food label for allergens in the EU? |
| hq-0012 | csv_di | gmp | 0.28 | We're piloting a chatbot to draft batch record review summaries for QA. Since it can give different answers to the same prompt, does the AI guidance let us use it for that, or is it off-limits for anything touching product quality or data integrity? |
| hq-0404 | submissions | gmp | 0.28 | We have a combination product with two components and a drug product made from two active substances. How many files should we upload for the quality summary, and do we need one per manufacturer site? |
