# Data quality report: extraction and chunking

Generated: 2026-12-23 14:24 UTC · code version (git): `no commit yet` ·
chunker version: `1.2` · max words per chunk: 300 · overlap: 50 words ·
sample seed: 42

## Summary

- **24 documents**, 788 pages,
  295,148 words extracted, 280,483 kept after cleaning
  (95.0%).
- **1378 chunks**. Words per chunk: min 14, median 254,
  90th percentile 296, max 300.
- **93% of chunks have a detected section number**; the rest come from front matter,
  unnumbered documents or text before the first heading.
- Pages with almost no extractable text: 4
  (a scanned page would need OCR, which is out of scope).

## Checks

| check | count |
|---|---|
| duplicate chunk IDs | 0 |
| empty chunks | 0 |
| chunks with page_start > page_end | 0 |
| chunks over the word limit | 0 |
| exact duplicate texts (informational) | 2 |
| short chunks < 30 words (informational) | 1 |

## Chunks by topic

| topic | documents | chunks |
|---|---|---|
| csv_di | 8 | 321 |
| gcp | 4 | 268 |
| gmp | 4 | 154 |
| pv | 4 | 376 |
| submissions | 4 | 259 |

## Per document

| doc_id | pages | pages_without_text | words_extracted | words_kept | sections_detected | chunks | median_words | with_section | header_footer_lines | toc_pages |
|---|---|---|---|---|---|---|---|---|---|---|
| ich_e6r3 | 99 | 0 | 34531 | 33246 | 366 | 154 | 262 | 99% | 182 | 5 |
| ich_e8r1 | 29 | 2 | 11021 | 10609 | 39 | 51 | 270 | 96% | 46 | 2 |
| ich_e9r1 | 22 | 0 | 9395 | 9171 | 15 | 42 | 282 | 95% | 39 | 1 |
| fda_rbm_qa | 13 | 0 | 4313 | 4234 | 14 | 21 | 264 | 90% | 20 | 1 |
| ec_gmp_annex11 | 5 | 0 | 1602 | 1602 | 37 | 14 | 84 | 93% | 0 | 0 |
| fda_part11 | 12 | 0 | 4253 | 3782 | 12 | 20 | 217 | 90% | 9 | 1 |
| fda_data_integrity | 17 | 0 | 5934 | 5503 | 21 | 30 | 168 | 97% | 26 | 2 |
| ema_cs_clinical_trials | 52 | 0 | 22225 | 21018 | 121 | 102 | 240 | 87% | 96 | 3 |
| fda_esystems_ci_qa | 28 | 0 | 10748 | 10588 | 52 | 64 | 190 | 97% | 50 | 1 |
| ema_ai_reflection | 18 | 0 | 7961 | 7497 | 32 | 36 | 247 | 97% | 48 | 1 |
| fda_ai_decision_making | 23 | 0 | 10018 | 9126 | 16 | 44 | 262 | 95% | 80 | 1 |
| ec_gmp_annex22_draft | 6 | 0 | 2519 | 2311 | 15 | 11 | 266 | 100% | 5 | 0 |
| ich_e2a | 12 | 0 | 3755 | 3704 | 15 | 22 | 168 | 95% | 24 | 0 |
| ich_e2dr1 | 26 | 0 | 9851 | 9356 | 55 | 44 | 232 | 95% | 49 | 2 |
| ema_gvp_vi | 144 | 0 | 56526 | 52795 | 122 | 267 | 257 | 99% | 278 | 4 |
| ema_gvp_ix | 23 | 0 | 9245 | 8700 | 27 | 43 | 266 | 98% | 21 | 1 |
| ich_q9r1 | 29 | 0 | 9719 | 9289 | 26 | 45 | 267 | 78% | 50 | 2 |
| ich_q10 | 21 | 0 | 5600 | 5166 | 39 | 25 | 223 | 92% | 40 | 2 |
| ich_q7 | 49 | 0 | 18396 | 17296 | 456 | 71 | 274 | 99% | 90 | 4 |
| ec_gmp_ch4 | 9 | 0 | 2972 | 2972 | 32 | 13 | 242 | 77% | 0 | 0 |
| ich_m4r4 | 24 | 0 | 7778 | 7603 | 49 | 38 | 278 | 47% | 65 | 0 |
| ich_m4er2 | 64 | 2 | 20395 | 19173 | 63 | 94 | 255 | 95% | 165 | 4 |
| ec_smpc | 29 | 0 | 14433 | 14317 | 20 | 66 | 282 | 82% | 29 | 0 |
| fda_plr_labeling | 34 | 0 | 11958 | 11425 | 39 | 61 | 213 | 98% | 67 | 2 |

`words_kept` excludes repeated headers/footers, page numbers and table-of-contents pages.

## Random sample (one chunk per document, for manual inspection)

**ec_gmp_annex11::0009** · section `12–12.4` · heading: 12. Security · pages 4–4 · 103 words

> 12. Security 12.1 Physical and/or logical controls should be in place to restrict access to computerised system to authorised persons. Suitable methods of preventing unauthorised entry to the system may include the use of keys, pass cards, personal codes with passwords, biometrics, restricted access to computer equipment and data storage areas. 12.2 The extent of security controls depends on the c…

**ec_gmp_annex22_draft::0000** · section `10` · heading: 10. Operation · pages 1–2 · 267 words

> Annex 22: Artificial Intelligence 1 Reasons for changes: Not applicable (new annex). 2 Document map 3 1. Scope 2. Principles 3. Intended Use 4. Acceptance Criteria 5. Test Data 6. Test Data Independency 7. Test Execution 8. Explainability 9. Confidence 10. Operation Glossary 1. Scope This annex applies to all types of computerised systems used in the manufacturing of medicinal products and active …

**ec_gmp_ch4::0001** · section `—` · heading: — · pages 2–3 · 299 words

> Quality Management System. Documentation may exist in a variety of forms, including paper-based, electronic or photographic media. The main objective of the system of documentation utilized must be to establish, control, monitor and record all activities which directly or indirectly impact on all aspects of the quality of medicinal products. The Quality Management System should include sufficient …

**ec_smpc::0040** · section `4.8` · heading: 4.8 Undesirable effects · pages 18–18 · 251 words

> representing the highest frequency should be chosen unless a more specific method has been applied and thus resulted in an estimate of clearly higher validity, e.g. a pooled analysis across suitable studies. Sources of data should use population exposed to the doses and treatment duration as recommended in the SmPC. Reactions that are reported under different terms but represent the same phenomeno…

**ema_ai_reflection::0015** · section `2.5.1` · heading: 2.5.1. Data acquisition and augmentation · pages 9–9 · 93 words

> includes, but is not limited to, geometric transformations, truncation and merging, addition of noise and of change of contrast/brightness/colour depth/resolution of imaging data. Similarly, synthetic data of other modalities may in some cases be useful for expanding the training dataset, both for increasing model performance and in relation to non-discrimination. If limitations in the training da…

**ema_cs_clinical_trials::0074** · section `A5.1.1.1` · heading: A5.1.1.1 System design · pages 40–41 · 274 words

> A5.1.1.1 System design Electronic patient reported outcome (ePRO) should be designed to meet the specific needs of the end users. It is recommended to involve representatives of intended site staff and of the intended trial participant population, where relevant, in the development and testing. One of the advantages of using an ePRO system is that the timestamps of data entry are recorded. The tim…

**ema_gvp_ix::0021** · section `IX.C.1.2` · heading: IX.C.1.2. Responsibilities within the EU regulatory network · pages 11–12 · 112 words

> in the fulfilment of its tasks [IR Art 22(1)]. For active substances contained in nationally authorised products authorised in more than one Member State and for which no Lead Member State has been appointed, the national competent authorities should perform signal validation and confirmation of the signals it has detected. EMA/827661/2011 Rev 2 of 23 November 2026 Page 12/23 The PRAC is responsib…

**ema_gvp_vi::0071** · section `VI.C.2.2` · heading: VI.C.2.2. Responsibilities of the marketing authorisation holder in the EU · pages 33–33 · 247 words

> for Medicines for Human Use24, the routine request for follow-up by the marketing authorisation holder is not foreseen. If the follow-up of an ICSR is necessary for a specific situation, a justification should be provided with the request, which should be addressed directly to the sender organisation of the ICSR. Pharmacovigilance data and documents relating to individual authorised medicinal prod…

**fda_ai_decision_making::0030** · section `IV.C` · heading: IV.A.1 to address the question of interest “Which participants can be considered · pages 16–17 · 254 words

> under-fitting (e.g., regularization techniques). − Training hyperparameters (e.g., the loss function and learning rate). • Specify whether a pre-trained model (or multiple pre-trained models) was used. − If a pre-trained model was used, specify the dataset that was used for pre-training and how the pre-trained model was developed and/or obtained. • Describe the use of ensemble methods. • Explain a…

**fda_data_integrity::0018** · section `9` · heading: 9. Can electronic copies be used as accurate reproductions of paper or electroni · pages 12–13 · 202 words

> 9. Can electronic copies be used as accurate reproductions of paper or electronic records? Yes. Electronic copies can be used as true copies of paper or electronic records, provided the copies preserve the content and meaning of the original record, which includes all metadata 12 See guidance for industry Quality Systems Approach to Pharmaceutical CGMP Regulations. See also guidance for industry C…

**fda_esystems_ci_qa::0015** · section `Q4` · heading: Q4. Is FDA recommending that electronic records from medical service providers n · pages 9–9 · 84 words

> Q4. Is FDA recommending that electronic records from medical service providers not involved in the clinical investigation be certified? No. FDA is not recommending certification for electronic copies of records from medical service providers such as hospitals, laboratories, or health care practitioners not involved in the clinical investigation (e.g., copies of paper health records or EHRs contain…

**fda_part11::0019** · section `3–4` · heading: 3. Guidance for Industry, FDA Reviewers, and Compliance on Off-The-Shelf Softwar · pages 12–12 · 104 words

> 3. Guidance for Industry, FDA Reviewers, and Compliance on Off-The-Shelf Software Use in Medical Devices (FDA, Center for Devices and Radiological Health, 1999) (http://www.fda.gov/cdrh/ode/guidance/585.html) 4. Pharmaceutical CGMPs for the 21st Century: A Risk-Based Approach; A Science and Risk-Based Approach to Product Quality Regulation Incorporating an Integrated Quality Systems Approach (FDA …

**fda_plr_labeling::0003** · section `II` · heading: II. BACKGROUND · pages 6–6 · 155 words

> §§ 201.56(d) and 201.57 are subject to the labeling requirements under §§ 201.56(e) and 201.80. The final rule also made minor changes to these regulations. For the purpose of this guidance, the term PLR format refers to labeling that meets the content and format requirements at §§ 201.56(d) and 201.57. The term old format refers to labeling that meets the requirements at §§ 201.56(e) and 201.80. …

**fda_rbm_qa::0009** · section `Q1` · heading: Q1. What is the purpose of the risk assessment and should sponsors document thei · pages 7–7 · 136 words

> to protect the rights, safety, and welfare of participants in the clinical investigation and the integrity of data generated during the investigation. When new risks are identified, their potential impact across that product development program, as well as on the sponsor’s other product development programs, as appropriate, should be considered. If a risk-based monitoring approach is being used, F…

**ich_e2a::0012** · section `2–3` · heading: 2. All Other Serious, Unexpected ADRs · pages 7–8 · 146 words

> 2. All Other Serious, Unexpected ADRs Serious, unexpected reactions (ADRs) that are not fatal or life-threatening must be filed as soon as possible but no later than 15 calendar days after first knowledge by the sponsor that the case meets the minimum criteria for expedited reporting. 3. Minimum criteria for reporting Information for final description and evaluation of a case report may not be ava…

**ich_e2dr1::0021** · section `4.3.2` · heading: 4.3.2 Digital Platforms Not Under the Responsibility of the MAH · pages 14–15 · 275 words

> 4.3.2 Digital Platforms Not Under the Responsibility of the MAH MAHs are not expected to screen or review digital platforms not under their responsibility for AE(s)/ADR(s). However, if an MAH screens or accesses data from a digital platform not under its responsibility, and the MAH’s activity is conducted in a planned manner consistent with an organised data collection, the MAH should consider the…

**ich_e6r3::0117** · section `A.3.4` · heading: A.3.4 Physical, Chemical and Pharmaceutical Properties and Formulation · pages 74–74 · 95 words

> A.3.4 Physical, Chemical and Pharmaceutical Properties and Formulation A description should be provided of the investigational product substance(s) (including the chemical and/or structural formula(e)), and a brief summary should be given of the relevant physical, chemical and pharmaceutical properties. To permit appropriate safety measures to be taken in the course of the trial, a description of …

**ich_e8r1::0006** · section `4` · heading: 4. Provide a guide to the ICH efficacy documents to facilitate user's access · pages 8–9 · 299 words

> to ensure all study procedures and assessments are necessary from a scientific viewpoint and do not place undue burden on study participants. 2.2 Scientific Approach in Clinical Study Design, Planning, Conduct, Analysis, and Reporting The essence of clinical research is to ask important questions and answer them with appropriate studies. The primary objectives of any study should reflect the resea…

**ich_e9r1::0029** · section `A.4` · heading: A.4. IMPACT ON TRIAL DESIGN AND CONDUCT · pages 16–16 · 285 words

> external validity of the trial. For example, selection of the trial population or use of titration schemes or concomitant medications to mitigate the impact of toxicity might not be suitable if those same measures would not be implemented in clinical practice. Randomisation and blinding remain cornerstones of controlled clinical trials. Design techniques for avoiding bias are addressed in Section …

**ich_m4er2::0033** · section `2.7.2.3` · heading: 2.7.2.3 Comparison and Analyses of Results Across Studies · pages 23–23 · 79 words

> PK, or PD database.  PK studies that were performed to determine whether foreign clinical data could be extrapolated to the new region (see ICH E5). The result of the studies and analysis of the similarity of the PK data between regions or races should be summarised in this section. Such studies that use PD biomarkers (but do not evaluate clinical efficacy) may similarly be summarised here. An in…

**ich_m4r4::0007** · section `5.1–5.4` · heading: 5.1 Table of Contents of Module 5 · pages 7–8 · 300 words

> 5.1 Table of Contents of Module 5 5.2 Tabular Listing of All Clinical Studies 5.3 Clinical Study Reports 5.4 Literature References ANNEX : Granularity Document The CTD specifies many section headings and numbers. Could guidance be provided for all modules on headings in relation to document location and the section headings within those documents? Could guidance also be provided on where in the CT…

**ich_q10::0009** · section `2.7–2.8` · heading: 2.7 Management of Outsourced Activities and Purchased Materials · pages 10–11 · 223 words

> 2.7 Management of Outsourced Activities and Purchased Materials The pharmaceutical quality system, including the management responsibilities described in this section, extends to the control and review of any outsourced activities and quality of purchased materials. The pharmaceutical company is ultimately responsible to ensure processes are in place to assure the control of outsourced activities …

**ich_q7::0062** · section `19.1–19.3` · heading: 19.1 General · pages 43–43 · 266 words

> 19.1 General 19.10 Not all the controls in the previous sections of this Guide are appropriate for the manufacture of a new API for investigational use during its development. Section 19 provides specific guidance unique to these circumstances. 19.11 The controls used in the manufacture of APIs for use in clinical trials should be consistent with the stage of development of the drug product incorp…

**ich_q9r1::0039** · section `—` · heading: ANNEX II: POTENTIAL APPLICATIONS FOR QUALITY RISK MANAGEMENT · pages 23–24 · 275 words

> and history of the company or facility; • Robustness of a company’s quality risk management activities; • Complexity of the site; • Complexity of the manufacturing process; • Complexity of the product and its therapeutic significance; • Number and significance of quality defects (e.g., recall); • Results of previous audits/inspections; • Major changes of building, equipment, processes, key personn…

## Known limits

- **Tables** are extracted as plain text, row by row; their structure is lost (e.g. ICH Q7 Table 1).
- **Section detection is rule-based** (numbering patterns such as `4.2`, `VI.C.1.2`, `Q3`, `A.`);
  it can miss unnumbered headings or, rarely, take a numbered list item for a section.
- **Page numbers are physical PDF pages**, which can differ from the number printed on the page.
- **Footnote markers** stay attached to words (e.g. `activities21`) and footnote text appears where it
  is printed on the page.
