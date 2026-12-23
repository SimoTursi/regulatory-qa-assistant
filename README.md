# Regulatory Q&A Assistant for Life Sciences

> **Status: work in progress.** Results below will be filled in only with numbers actually measured.

**Business question:** people in pharma regulatory and clinical teams lose hours searching EMA, FDA and ICH guidelines.
Can an assistant answer regulatory questions quickly, **always cite the exact source passage**, and say
*"The provided documents do not cover this"* when the documents do not contain the answer?

**Human in the loop:** the assistant supports human review and never decides on its own.
It is not legal or regulatory advice. A specialist always verifies the cited source before acting.

## Approach (planned)

1. **Retrieval-Augmented Generation (RAG):** search a curated set of public guidance documents, then let a
   language model answer using only the retrieved passages, with citations (document, section, page).
2. **Question router:** a small classifier that labels each question by topic (GCP, computerised systems and
   data integrity, pharmacovigilance, GMP, submissions and labelling, out-of-scope) to filter search and flag
   out-of-scope questions.
3. **Validation in a GxP-inspired way:** requirements with IDs, a traceability matrix, a gold test set,
   an audit log of every answer. This project follows GxP-inspired practices; it does **not** claim GxP compliance.

## From customer problem to prototype

| Deliverable | File |
|---|---|
| Problem and stakeholders | `docs/01_problem_and_stakeholders.md` (to do) |
| Requirements | `docs/02_requirements.md` (to do) |
| Process map (as-is / to-be) | `docs/03_process_map.md` (to do) |
| Validation and test plan | `docs/04_validation.md` (to do) |
| Customer proposal | `docs/05_proposal.md` (to do) |
| System card | `docs/06_system_card.md` (to do) |

## Repository layout

```
src/regqa/      pipeline code (ingest, chunk, embed, retrieve, generate, router, evaluate, audit log)
data/raw/       downloaded source documents (not versioned) + manifest.csv (versioned)
data/processed/ chunk tables and indexes (not versioned)
docs/           consulting deliverables
notebooks/      short notebooks that tell the story
exercises/      worked exercises for new tools
tests/          pytest suite
reports/        evaluation outputs
```

## How to run

```bash
make install          # creates .venv and installs pinned dependencies
cp .env.example .env  # then add your API key, or use `ant auth login`
make test
```

## Data and reuse terms

Only public documents are used. Reuse terms for each source (EMA, FDA, ICH) will be checked and documented here.
Documents that cannot be redistributed are not committed: only the download script and the manifest are.
