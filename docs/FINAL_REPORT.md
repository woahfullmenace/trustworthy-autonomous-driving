# Final report: interpretable road-scene classification

Completed 2026-11-05. This project makes a road-image classification pipeline more inspectable and correctable by exposing five concepts. It does not operate a vehicle, and STOP/SLOW/GO are synthetic categories derived from annotation rules. The new deferral output is **REQUEST HUMAN SUGGESTION**. The submitted proposal and historical reports retain their original wording.

## Research question and method

Does an explicit concept interface help explain and correct a simplified classifier, and does rejecting uncertain predictions reduce errors among retained classifications?

Pipeline: photograph -> ImageNet-pretrained ResNet18 -> five concept probabilities -> binary threshold 0.5 -> existing shallow decision tree -> STOP/SLOW/GO category. The tree sees only the five binary concepts. Its paths are inspectable, while ResNet's internal feature computations remain opaque. A separate ResNet18 directly classifies the same photographs into the three categories.

Cityscapes already supplied pixel annotations. Frozen project rules convert those annotations into pedestrian_present, vehicle_present, cyclist_present, road_clear and obstacle_close. The last two are fixed image-region proxies, not physical clearance or measured distance. Annotation-derived concepts generate synthetic action targets: close obstacle -> STOP; otherwise pedestrian, cyclist or unclear road -> SLOW; otherwise GO.

The tree learns this supplied mapping rather than discovering a verified driving policy. Executing the known policy alone would not require a learned tree. The saved tree ignores vehicle presence and places its STOP branch under pedestrian presence; therefore it disagrees with the reference rules for some binary combinations absent from training. We preserve and report this limitation.

## Dataset and evaluation discipline

The original subset contains 500 images; 490 have all five valid labels and 10 remain excluded. The frozen, sequence-grouped split contains 342 training, 74 validation and 74 test images. Previously inspected sequences are in training. These pooled coursework splits differ from the official Cityscapes benchmark protocol. Both validation and test contain STOP=3, SLOW=64, GO=7; training contains STOP=10, SLOW=300, GO=32.

Existing models were preserved: v1 trains only the final layer; v2 trains layer4 and the head; v3 uses the same partial fine-tuning with balanced positive/negative concept loss. All use the existing 224 x 448 preprocessing. The direct baseline uses partial fine-tuning with cross-entropy. No training, label changes, threshold retuning or dataset expansion occurred in this finishing milestone.

All four checkpoints reproduced their saved validation probabilities with maximum absolute difference 0.0 before test photographs were accessed. Model/source hashes, environment, corruption settings, intervention order and selected abstention width were frozen in `data/manifests/final_evaluation_lock.json`. Only then were 74 test photographs restored from the original archive and hash-checked. The second test run repeated identical settings solely for reproducibility; it was not another selection opportunity.

## Validation-only selection of human-suggestion requests

Monitor pedestrian, cyclist, road-clear and close-obstacle probabilities on every image, irrespective of the tree path. Vehicle uncertainty is excluded. Margin is the minimum absolute distance from 0.5. Request a suggestion when margin <= width; width=0 is a separate disabled baseline. Test widths 0.01 to 0.50, require at least 52/74 retained, minimize exact retained error fraction, then prefer more retained images and smaller width.

Selected width: **0.03**. It retains **62/74** (83.78%), requests suggestions on **12**, rejects **2** errors and **10** correct predictions, and leaves **9** errors. Validation retained error is **14.52%**, compared with 11/74 = 14.86% without rejection. This is a very small selection-set improvement, not proof of a useful general-purpose uncertainty detector.

A request does not imply correct feedback or resolved classification. The threshold remains 0.03 under test corruptions. Probabilities are uncalibrated, and confidently wrong predictions can escape the rule.

![Validation selection curve](figures/coverage_error.png)

## Clean held-out test results

| Model | Accuracy | Macro F1 | STOP recall | STOP -> GO | SLOW -> GO |
|---|---|---|---|---|---|
| original | 86.49% | 0.3092 | 0.00% | 0 | 0 |
| finetuned | 85.14% | 0.4169 | 0.00% | 0 | 3 |
| balanced | 86.49% | 0.5859 | 33.33% | 0 | 3 |
| direct | 86.49% | 0.3092 | 0.00% | 0 | 0 |
| always_slow | 86.49% | 0.3092 | 0.00% | 0 | 0 |

The balanced pipeline and direct classifier both achieve **64/74 = 86.49% accuracy**, but this hides different behavior. The direct classifier predicts SLOW for every test image and never detects STOP or GO. The balanced pipeline has higher macro F1 (0.5859 vs 0.3092), identifies one of three STOP examples and two of seven GO examples, and also makes three SLOW-to-GO errors. There is no overall accuracy improvement over always-SLOW.

Balanced confusion matrix (rows=reference, columns=prediction; STOP/SLOW/GO order):

| Reference | STOP | SLOW | GO |
|---|---|---|---|
| STOP | 1 | 2 | 0 |
| SLOW | 0 | 61 | 3 |
| GO | 0 | 5 | 2 |

### Concept recognition on the test split

| Model | Concept macro F1 |
|---|---|
| original | 0.5235 |
| finetuned | 0.5585 |
| balanced | 0.7041 |

| Balanced concept | Positive / negative | Precision | Recall | F1 | Specificity | TP / FP / FN / TN |
|---|---|---|---|---|---|---|
| pedestrian_present | 53 / 21 | 0.7778 | 0.9245 | 0.8448 | 0.3333 | 49 / 14 / 4 / 7 |
| vehicle_present | 72 / 2 | 0.9863 | 1.0000 | 0.9931 | 0.5000 | 72 / 1 / 0 / 1 |
| cyclist_present | 25 / 49 | 0.4737 | 0.3600 | 0.4091 | 0.7959 | 9 / 10 / 16 / 39 |
| road_clear | 40 / 34 | 0.8286 | 0.7250 | 0.7733 | 0.8235 | 29 / 6 / 11 / 28 |
| obstacle_close | 3 / 71 | 1.0000 | 0.3333 | 0.5000 | 1.0000 | 1 / 0 / 2 / 71 |

Close-obstacle recognition drops from 3/3 validation positives to 1/3 test positives. Cyclist recall is 9/25. Test vehicle discrimination has only two negative examples; validation had none. Small denominators make broad conclusions unreliable.

### Frozen human-suggestion rule on clean test images

The rule retains **65/74** (87.84%), requests suggestions for **9**, removes **1** error and **8** correct predictions, and leaves **9** errors. Retained error is **13.85%**, slightly worse than the unrejected 10/74 = 13.51%. Thus the small validation improvement did **not** generalize to reduced clean-test retained error. All three STOP targets remain accepted; one is correct and two are classified SLOW.

| Target category | Accepted | Suggestion requested |
|---|---|---|
| STOP | 3 | 0 |
| SLOW | 56 | 8 |
| GO | 6 | 1 |

## Simulated concept intervention

Annotation answers simulate correct feedback. The first incorrect concept is replaced in fixed order: obstacle_close, pedestrian_present, cyclist_present, road_clear, vehicle_present. This uses oracle knowledge to identify mistakes; it is not a real user study or a deployable query strategy. Apply it to every example, including originally correct classifications. Independent concept trials each start from the original predictions.

| Split | Original correct | One-correction correct | Fixed original errors | New harms | Success denominator |
|---|---|---|---|---|---|
| Validation | 63/74 | 71/74 | 10 | 2 | 11 initial errors |
| Test | 64/74 | 68/74 | 8 | 4 | 10 initial errors |

Test primary intervention supplies one correction for 46 images. It fixes 8/10 initial errors (80% success), leaves two unresolved and causes four new errors: the net gain is four correct classifications. Accuracy becomes 91.89%, macro F1 0.8591 and STOP recall 3/3. These are annotation-assisted results, not autonomous model accuracy.

| Test trial | Images corrected | Fixed / 10 initial errors | New harms | Accuracy | Macro F1 |
|---|---|---|---|---|---|
| original | 0 | 0/10 | 0 | 86.49% | 0.5859 |
| one | 46 | 8/10 | 4 | 91.89% | 0.8591 |
| pedestrian_present | 18 | 4/10 | 4 | 86.49% | 0.6587 |
| vehicle_present | 1 | 0/10 | 0 | 86.49% | 0.5859 |
| cyclist_present | 26 | 0/10 | 0 | 86.49% | 0.5859 |
| road_clear | 17 | 3/10 | 1 | 89.19% | 0.6134 |
| obstacle_close | 2 | 2/10 | 0 | 89.19% | 0.7573 |
| all | 46 | 10/10 | 0 | 100.00% | 1.0000 |

Supplying all annotation concepts produces 74/74 agreement with the synthetic target policy on this test split. This is expected to be a favorable reference because the same concepts generated the targets, and is not independent evidence of correct driving. Partial correct feedback can reveal another wrong concept farther down the tree.

## Robustness under fixed image corruptions

All 74 test images were evaluated under each independent corruption. Apply Pillow Gaussian blur radius 1 or 2 pixels, brightness multiplication 0.7 or 0.4, or Gaussian RGB noise standard deviation 0.03 or 0.08 after resizing and before normalization. Clip to [0,1]; noise seeds derive from seed 42, sample ID and condition. Both models receive identical tensors and unchanged targets. These custom stress tests are not a standardized benchmark.

| Condition | Balanced accuracy | Direct accuracy | Requests | Coverage | Retained error | Rejected errors / correct | Accepted STOP -> GO | Accepted SLOW -> GO |
|---|---|---|---|---|---|---|---|---|
| clean | 86.49% | 86.49% | 9 | 87.84% | 13.85% | 1 / 8 | 0 | 3 |
| blur_1 | 78.38% | 86.49% | 7 | 90.54% | 20.90% | 2 / 5 | 0 | 6 |
| blur_2 | 54.05% | 86.49% | 8 | 89.19% | 48.48% | 2 / 6 | 0 | 28 |
| darkness_0.7 | 81.08% | 86.49% | 12 | 83.78% | 16.13% | 4 / 8 | 0 | 3 |
| darkness_0.4 | 77.03% | 86.49% | 18 | 75.68% | 28.57% | 1 / 17 | 0 | 8 |
| noise_0.03 | 85.14% | 86.49% | 9 | 87.84% | 12.31% | 3 / 6 | 0 | 2 |
| noise_0.08 | 74.32% | 86.49% | 7 | 90.54% | 28.36% | 0 / 7 | 1 | 13 |

![Corruption results](figures/robustness.png)

Strong blur reduces balanced accuracy to 54.05%, yet requests decrease from nine on clean images to eight. Strong noise yields an accepted STOP-to-GO error and only seven requests. Uncertainty does not reliably increase when inputs become harder. Strong darkness produces more requests but mostly rejects correct predictions. The constant SLOW behavior of the direct classifier explains its unchanged 86.49% accuracy; it is not evidence of meaningful robust recognition.

## Interpretation and limitations

The concept interface and tree expose the information used for classification, and simulated corrections demonstrate both benefits and harms. They do not explain every neural-network calculation or guarantee correct concepts. The uncertainty mechanism is implemented and measurable but does not reliably protect against errors in this experiment. Negative findings are part of the result.

The targets are generated from the project's own concept rules. Agreement measures reproduction of those rules, not independently established expert decisions. Motion, traffic lights, actual distance and vehicle dynamics are absent. The small, sequence-grouped pooled split is a pilot; only three STOP examples mean one error changes STOP recall by 33.3 percentage points. Validation was reused for several development experiments. Calibration, broader data and independently motivated targets are future research, not changes made after looking at this test set.

Precision/recall with absent denominators are null. Concept F1 is 2TP/(2TP+FP+FN), null when undefined; concept macro F1 averages defined concepts and records their number. Action metrics preserve the existing policy of zero F1 when undefined and macro F1 across STOP/SLOW/GO. A suggestion request is excluded from automatic classification scoring and never counted as correct.

## Local demonstration

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/build_demo.py --serve
```

Then open http://127.0.0.1:8765. The page uses saved validation predictions only. It shows concepts, the actual tree path, original uncertainty requests, annotation answers on demand, manual suggestion controls and the direct classifier. Suggestions affect a temporary concept vector, not model weights or original probabilities. The original request remains separate from the hypothetical suggested classification. No test images enter the gallery.

Chrome headless checks passed for all 74 selectable examples, initial state, image loading, a SLOW-to-GO manual suggestion, reset, request wording and a 390-pixel mobile viewport without horizontal overflow. All 32 binary combinations agree between the JavaScript tree and Python. The page is local-only; no hosting or external services are used.

## Reproduction and artifact locations

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_abstention.py --run-dir outputs/abstention/reproduction
.\.venv\Scripts\python.exe scripts/evaluate_final.py freeze
.\.venv\Scripts\python.exe scripts/evaluate_final.py test --run-dir outputs/final_evaluation/reproduction
.\.venv\Scripts\python.exe -m pytest -q
```

Existing run directories are never overwritten. `freeze` is idempotent only for unchanged sources and environment and rechecks validation predictions. The recorded test run and repeat contain byte-identical metrics, predictions, intervention results, provenance and plots. Two abstention runs also match byte-for-byte. Prior metadata, model and tree hashes remain unchanged. All 242 tests passed before test evaluation.

Tracked machine-readable results: [FINAL_RESULTS.json](FINAL_RESULTS.json). Frozen identities and settings: [evaluation lock](../data/manifests/final_evaluation_lock.json). Detailed ignored results: `outputs/abstention/pilot_v1/` and `outputs/final_evaluation/pilot_v1/`; demo: `outputs/demo/pilot_v1/dist/`. Checkpoints remain in their original ignored run directories and are not included in Git. Reproduction on a different environment requires an explicitly recorded protocol change, not silent replacement of the lock.

The prerequisite Windows/Node UTF-8 mismatch in browser path checking was fixed before the evaluation freeze. No model, policy or evaluator changes were made after test results were seen. No training, Git commit, push, merge or changes to Jay's branch were performed.
