# Data sources and reuse terms

## Reuse terms (checked on 2026-12-23)

| Source | Terms (summary) | Conditions | Page read |
|---|---|---|---|
| EMA | Documents are © EMA and "may be reproduced and / or distributed, totally or in part", for non-commercial and commercial purposes | EMA acknowledged as the source in each copy; not for third-party content; EMA logo not allowed | https://www.ema.europa.eu/en/about-us/legal-notice |
| FDA | Website content is "not copyrighted" and in the public domain, unless otherwise noted | Credit appreciated, not required; recommended to record copy date and link to source; FDA name/logo not to imply endorsement | https://www.fda.gov/about-fda/about-website/website-policies |
| ICH | Material is protected by copyright and may be used, reproduced, adapted and distributed (except the ICH logo) | ICH copyright acknowledged at all times; changes clearly labelled; no implied ICH endorsement; not for third-party content | https://ich.org/legal-mentions/ |
| European Commission (EudraLex, e.g. EU GMP Annex 11) | Content owned by the EU is licensed under CC BY 4.0 (Commission Decision 2011/833/EU) | Appropriate credit and changes indicated; only the Official Journal is legally authentic | https://commission.europa.eu/legal-notice_en |

**Decision:** although all four sources allow redistribution with attribution, the PDFs are **not committed**
to Git. The repository contains the download script and `data/raw/manifest.csv` (URL, download date,
version, SHA-256). Reasons: the repository stays light, users always fetch the official copy, and the
manifest proves which exact version was used. The README will credit each source as required above.

## Final document list (step 2)

The authoritative list, with exact version, status, issue date, PDF URL and landing page, is
[`data/sources.csv`](../data/sources.csv) (24 documents, URLs verified on 2026-12-23 from the official landing pages).
Hashes and download dates are in `data/raw/manifest.csv`. Changes from the candidate list below:

- **ICH E6(R3)**: the consolidated guideline is used (Principles, Annex 1 and Annex 2 in one PDF).
- **Added: EU GMP draft Annex 22 (Artificial Intelligence)**, consultation draft July 2025, as context for the AI topic.
  It is marked `draft`; answers based on it must say so. The 2025 draft revisions of Chapter 4 and Annex 11 are
  **not** included, to avoid mixing in-force and draft versions of the same text.
- **FDA AI guidance** is still a **draft** (January 2025) and is marked as such.
- **FDA documents are downloaded manually.** fda.gov blocks automated clients (bot protection). The script
  respects this: it does not retry or impersonate a browser. The six FDA PDFs are saved by hand from their
  landing pages; the manifest marks them `acquisition = manual` and still records their hash and date.

## Candidate documents (as approved in step 1)

Each topic has at least four documents, so the question router can be split **by document**
(train / validation / test never share a document).

| # | Topic | Document | Issuer |
|---|---|---|---|
| 1 | GCP / clinical trials | ICH E6(R3) Guideline for Good Clinical Practice | ICH |
| 2 | GCP / clinical trials | ICH E8(R1) General Considerations for Clinical Studies | ICH |
| 3 | GCP / clinical trials | A Risk-Based Approach to Monitoring of Clinical Investigations, Q&A | FDA |
| 4 | GCP / clinical trials | ICH E9(R1) Addendum on Estimands and Sensitivity Analysis | ICH |
| 5 | Computerised systems and data integrity | EU GMP Annex 11: Computerised Systems | European Commission |
| 6 | Computerised systems and data integrity | Part 11, Electronic Records; Electronic Signatures: Scope and Application | FDA |
| 7 | Computerised systems and data integrity | Data Integrity and Compliance With Drug CGMP, Q&A | FDA |
| 8 | Computerised systems and data integrity | Guideline on computerised systems and electronic data in clinical trials | EMA |
| 9 | Computerised systems and data integrity | Electronic Systems, Electronic Records, and Electronic Signatures in Clinical Investigations, Q&A | FDA |
| 10 | Pharmacovigilance | ICH E2A Clinical Safety Data Management: Definitions and Standards for Expedited Reporting | ICH |
| 11 | Pharmacovigilance | ICH E2D(R1) Post-Approval Safety Data Management | ICH |
| 12 | Pharmacovigilance | GVP Module VI: Collection, management and submission of reports of suspected adverse reactions | EMA |
| 13 | Pharmacovigilance | GVP Module IX: Signal management | EMA |
| 14 | GMP / manufacturing | ICH Q9(R1) Quality Risk Management | ICH |
| 15 | GMP / manufacturing | ICH Q10 Pharmaceutical Quality System | ICH |
| 16 | GMP / manufacturing | ICH Q7 Good Manufacturing Practice for Active Pharmaceutical Ingredients | ICH |
| 17 | GMP / manufacturing | EU GMP Part I, Chapter 4: Documentation | European Commission |
| 18 | Submissions and labelling | ICH M4 Organisation of the Common Technical Document | ICH |
| 19 | Submissions and labelling | Guideline on Summary of Product Characteristics (SmPC) | European Commission |
| 20 | Submissions and labelling | Labeling for Human Prescription Drug and Biological Products: Implementing the PLR Content and Format Requirements | FDA |
| 21 | Submissions and labelling | ICH M4E(R2) Common Technical Document: Efficacy | ICH |
| 22 | AI in regulated work (context) | Reflection paper on the use of AI in the medicinal product lifecycle | EMA |
| 23 | AI in regulated work (context) | Considerations for the Use of AI to Support Regulatory Decision-Making for Drug and Biological Products | FDA |

Notes:
- Documents 22–23 are kept as context for the AI topic (useful in the demo and in the system card). They are
  mapped to the "computerised systems and data integrity" topic for the router.
- Some FDA documents were published as drafts; in step 2 the current status (draft or final) and version date
  of every document is recorded in the manifest.
- EMA GVP modules are long; if extraction or size becomes a problem, only the relevant chapters are kept and
  this is stated in the data quality report.
