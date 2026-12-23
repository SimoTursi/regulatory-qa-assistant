# Faithfulness judge · run 20261223T165046Z (prompt 1.1)

Judge `claude-haiku-5-5` (effort high), judge prompt 1.0, repeat 1 only, commit `74fc064-dirty`. The judge is the same model that wrote the answers: treat these figures as an upper bound until the manual review measures agreement.

<!-- figures:start -->

![judge verdicts](figures/judge_verdicts_p1.1.png)

<!-- figures:end -->

| Measure | Result |
|---|---|
| Answers judged | 39 |
| Statements judged | 199 |
| Supported | 169 |
| Partially supported | 30 |
| Not supported | 0 |
| Judge errors or skipped statements | 0 |
| Statements fully supported | 85% |
| Answers with every statement supported | 49% |

Answer vs gold evidence, by evaluation outcome (answers):

- answered_cites_gold: consistent 32
- answered_other_passages: not_addressed 3, partially_consistent 4

Human check (not done yet): the blind manual review sample (`data/eval/manual_review_faithfulness_p1.1.csv`, 20 random statements, seed 42) is left empty for now. When it is filled in, `make judge-agreement` counts how often the judge and the human reviewer give the same verdict and lists where they differ.
