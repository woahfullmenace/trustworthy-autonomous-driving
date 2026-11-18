# IEEE coursework draft report

The main deliverables are:

- [Editable Word document](IEEE_Coursework_Draft.docx)
- [Nine-page PDF for peer review](IEEE_Coursework_Draft.pdf)
- [Rubric checklist](RUBRIC_CHECKLIST.md)
- [Quality-check record](QUALITY_CHECKS.json)

The full draft uses the requested author order and contains six figures, eight tables and eight references. It explains the project in plain language and reports both positive and negative findings. No cover page, invented affiliations, email addresses or individual contribution claims are included.

## Editable sources

`source/manuscript.md` contains the prose. `source/build_report.py` produces the Word document and tables from saved results. `source/make_figures.py` produces the diagrams and plots. `source/tables.json` preserves the exact values displayed in the tables.

The `figures/` directory contains editable SVG originals, vector PDFs and 450-dpi PNGs:

| File prefix | Figure |
|---|---|
| `01_pipeline` | Direct ResNet classifier versus concept-and-tree pipeline |
| `02_labels` | Existing annotations, concept targets and synthetic category targets |
| `03_tree` | Actual saved decision tree, including its pedestrian-dependent STOP branch |
| `04_suggestions` | Uncertainty requests and separate concept-editing pathways |
| `05_uncertainty` | Validation coverage and retained-error curve |
| `06_robustness` | Fixed corruption results and uncertainty behavior |

Figures 1–4 are original diagrams drawn for this paper. Figures 5–6 are redrawn from the existing saved results; generating them does not run an experiment. Diagram text remains editable in SVG files.

## Template and rendering

The layout is based on the official IEEE conference Word template distributed on an IEEE conference website. The central IEEE download returned an empty response, so its IEEE-hosted US Letter copy was used. Both the original and a working copy are preserved under `source/`. The working copy normalizes strict OOXML namespaces for document-generation compatibility. Template instructions and example content are absent from the delivered report.

Template URLs, hashes, source identities and verified references are recorded in `source/provenance.json`. The report preserves the template's US Letter dimensions, margins, two-column geometry and main type sizes. The title and author block span the page; the body uses Times New Roman 10 pt, with 8 pt captions and references.

The PDF was exported directly from the delivered DOCX using an isolated LibreOffice 26.8.3 renderer. All nine pages were visually checked. Word pagination can vary with application and fonts; the supplied PDF fixes the reviewed layout. Microsoft Word's unattended export stalled in this environment, so it was not used for final rendering.

## Rebuilding locally

Do not install document tools into or upgrade the frozen experiment environment. The existing local report setup uses isolated packages under ignored `outputs/report_tools/` and an extracted renderer under `outputs/report_renderer/`. It adds no project runtime dependency. The scripts below read saved artifacts and write only this report and its figure files.

From the recovered repository root:

```powershell
.\.venv\Scripts\python.exe docs/draft_report/source/make_figures.py
.\.venv\Scripts\python.exe docs/draft_report/source/build_report.py
$reportProfileUri = ([System.Uri](Join-Path (Get-Location) 'outputs/report_qa/lo_profile')).AbsoluteUri
& .\outputs\report_renderer\program\soffice.com "-env:UserInstallation=$reportProfileUri" --headless --convert-to pdf --outdir docs/draft_report docs/draft_report/IEEE_Coursework_Draft.docx
.\.venv\Scripts\python.exe docs/draft_report/source/verify_report.py
```

On another machine, use a separate document-generation environment with Python, python-docx, matplotlib and PyMuPDF, plus Word or LibreOffice for export. Rebuilding also requires the referenced saved result files, which are intentionally not all tracked in Git. No checkpoint inference or training is required. Review pagination after changing prose or figures; the verifier expects this delivered draft to remain nine pages.

You can edit the Word document directly. Rebuilding from the Markdown source will replace those direct Word edits, so choose one editing workflow and preserve your changes accordingly.

## Scope and evidence

The evaluation lock and all recorded source/output hashes were rechecked. Existing model checkpoints, labels, splits, reports and proposal were preserved. Preparation did not rerun experiments, retrain models, access new test examples, commit or push. The earlier 242-test result is attributed to the saved experiment verification; it is not a claim that the training/evaluation suite was rerun while writing the report.

The completed draft is ready for author review and the rubric's peer-review stage. Remaining work is feedback and submission revision, not an unfinished training milestone.
