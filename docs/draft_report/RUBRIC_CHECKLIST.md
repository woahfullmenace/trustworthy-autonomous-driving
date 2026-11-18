# Draft-report rubric checklist

Report: **Interpretable Road-Scene Classification with Concept Bottlenecks and Human Suggestions**  
Authors: Jaykumar Kabra — DAL169429; Shreyas Ranga — DAL277849  
Checked: 18 November 2026. This is a coverage checklist, not an awarded grade.

| Rubric criterion | Available points | Evidence in the delivered draft |
|---|---:|---|
| Completeness | 2 | Abstract and introduction (p. 1); related work (p. 2); data and label construction (pp. 2–3); method (pp. 3–5); setup and metrics (pp. 5–6); validation and test results (pp. 6–8); discussion (pp. 8–9); progress status, conclusion and references (p. 9). Each section contains substantive prose. |
| Clarity for reviewers | 2 | Terms are defined in plain language. Six captioned figures explain the two pipelines, annotation-derived labels, real learned tree, suggestion workflow, uncertainty and corruption results. Eight tables show support, denominators and comparisons. Validation, test and assisted results are clearly separated. |
| Format and length | 1 | Matching DOCX and PDF based on the IEEE-hosted US Letter conference Word template. The PDF has **9 pages**, including references. Two columns, Times New Roman body text at 10 pt, standard margins, numbered sections, captions and citations. No cover page or enlarged formatting. |

## Required content checks

- [x] Explains what ResNet does and what concepts add; does not claim its internal calculations become transparent.
- [x] Separates original Cityscapes pixel annotations from predicted concepts and annotation-derived synthetic targets.
- [x] Documents five concept rules, excluded images and the 342/74/74 sequence-grouped split.
- [x] Covers all three concept models, the learned tree, direct classifier and always-SLOW.
- [x] Reports correction gains **and** harms; assisted accuracy is not presented as ordinary model accuracy.
- [x] Uses **REQUEST HUMAN SUGGESTION** and explains that requests are not successful classifications.
- [x] Reports the negative clean-test abstention finding and corruption failures.
- [x] States synthetic-target circularity, learned-tree deviations, imbalance, small samples, repeated validation use and uncalibrated probabilities.
- [x] Distinguishes completed experiments from remaining peer review and final submission revisions in Section VIII.
- [x] Places possible future research outside unfinished coursework.
- [x] Eight references checked against original papers or official dataset definitions.

## Delivery checks

- [x] PDF exported from the delivered editable Word document.
- [x] All nine rendered pages visually inspected; no clipped text, overlapping diagrams, split table rows or detached captions found.
- [x] Four explanatory diagrams and two saved-result plots supplied as SVG, PDF and 450-dpi PNG, with generation source.
- [x] All six figures and eight tables are referenced in the text; all eight references are cited.
- [x] Key numerical claims and saved experiment hashes checked; details in `QUALITY_CHECKS.json` and `source/provenance.json`.
- [x] No models retrained, experiments rerun, frozen files modified, commits made or pushes performed.

Before submission, the authors should read the draft, incorporate peer feedback and confirm any additional course submission instructions. Word pagination can change across applications; use the supplied nine-page PDF for peer review.
