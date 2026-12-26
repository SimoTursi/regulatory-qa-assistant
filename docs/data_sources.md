# Data sources

The project uses 24 public guidelines. The full list, with what each one covers, version, status,
date and address, is in
[`data/sources.csv`](../data/sources.csv). The hash and download date of each file are in
[`data/raw/manifest.csv`](../data/raw/manifest.csv).

## Reuse terms (checked on 23 December 2026)

| Source | What is allowed | Conditions | Page |
|---|---|---|---|
| EMA | Reproduction and distribution, also commercial | Name EMA as the source; do not use the logo | [Legal notice](https://www.ema.europa.eu/en/about-us/legal-notice) |
| European Commission | Reuse under the CC BY 4.0 licence | Give credit and indicate changes | [Legal notice](https://commission.europa.eu/legal-notice_en) |
| FDA | Public domain, unless otherwise noted | Do not suggest that the FDA endorses the project | [Website policies](https://www.fda.gov/about-fda/about-website/website-policies) |
| ICH | Use, reproduction, adaptation and distribution | Acknowledge the ICH copyright; label changes; do not use the logo | [Legal mentions](https://ich.org/legal-mentions/) |

The PDFs are not in the repository. It stays light, and everyone downloads the official copy.

## The FDA files

The FDA website blocks automatic downloads, and the code respects that. The six FDA files must be saved by hand:

1. open the `landing_page` address of each FDA row in `data/sources.csv`;
2. save the PDF in `data/raw/` with the name shown by `make ingest`;
3. run `make ingest` again: it records the files.

## Drafts

Two documents are drafts and are marked `draft` in the list: EU GMP Annex 22 on artificial intelligence (July 2025) and the
FDA guidance on AI in regulatory decisions (January 2025). Their content may change.
