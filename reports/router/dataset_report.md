# Router question set · quality report

![Questions per label](figures/dataset_questions_per_label.png)

![Lexical overlap of generated questions](figures/dataset_overlap.png)

Generated questions: `data/router/questions_haiku.csv` · out-of-scope: `data/router/questions_out_of_scope.csv` · commit `7b564d6-dirty`.

| Measure | Result |
|---|---|
| Usable questions (after both filters) | 547 |
| Dropped: question names a corpus document code | 8 |
| Failed generation calls | 0 |
| Median question length (words) | 17 |
| Median lexical overlap with source passage | 0.45 |
| Same measure on the gold dev questions (reference) | 0.667 |
| Questions with overlap > 0.8 | 0.069 |
| Near-duplicate pairs (cosine >= 0.9) | 0 |
| Dropped: too close to an evaluation question (cosine >= 0.8) | 1 |

Lexical overlap = share of a question's content words that also appear in the passage it was written from (1.0 = every word copied). High overlap makes the router's job unrealistically easy.

| Label | Questions | Documents |
|---|---|---|
| csv_di | 92 | 8 |
| gcp | 100 | 4 |
| gmp | 98 | 4 |
| out_of_scope | 60 | 10 |
| pv | 100 | 4 |
| submissions | 98 | 4 |

Overlap by style (median): {'short': 0.6, 'situation': 0.381}

Dropped for a document code: {"qid": "hq-0183", "code": "part 11"}, {"qid": "hq-0185", "code": "part 11"}, {"qid": "hq-0189", "code": "Part 11"}, {"qid": "hq-0191", "code": "part 11"}, {"qid": "hq-0373", "code": "M4E"}, {"qid": "hq-0374", "code": "M4E"}, {"qid": "hq-0421", "code": "ICH Q10"}, {"qid": "hq-0441", "code": "ICH Q10"}

Dropped as too close to an evaluation question: {"qid": "hq-0351", "cosine": 0.813}
