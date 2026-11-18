# Requests for human suggestions

The classifier now reports **REQUEST HUMAN SUGGESTION** when an important concept is uncertain. This requests review of concepts, not transfer of vehicle control. The project performs synthetic road-scene classification.

Policy abstention-v1.0 selected width 0.03 using validation only. It checks all four action-relevant concepts, excludes vehicle presence, and retains at least 52/74 validation examples. Width 0 disables requests; other widths use inclusive margin <= width. Ties use exact error fractions, then higher coverage, then smaller width.

| Split | Retained | Requests | Errors rejected | Correct rejected | Remaining errors | Retained error |
|---|---|---|---|---|---|---|
| Validation | 62 | 12 | 2 | 10 | 9 | 14.52% |
| Test | 65 | 9 | 1 | 8 | 9 | 13.85% |

The validation improvement was marginal and did not generalize to lower clean-test retained error. Confident mistakes remain. Requests are never counted as correct classifications or automatically resolved suggestions. See [final report](FINAL_REPORT.md) for corruption results and full limitations.

Run `.\.venv\Scripts\python.exe scripts/evaluate_abstention.py --run-dir outputs/abstention/NEW_NAME` to reproduce selection. Saved selection is under `outputs/abstention/pilot_v1`; the frozen final-evaluation manifest binds it to subsequent test evaluation. The local demo shows each validation example's triggering concepts.
