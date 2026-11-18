# Coursework project instructions

Read PROJECT_PROPOSAL.md before implementing project behavior. Preserve the submitted proposal and historical reports.

Current framing: interpretable road-scene classification, not vehicle control. The pipeline is photograph -> ResNet18 -> five concepts -> shallow decision tree -> synthetic STOP / SLOW / GO category. New user-facing abstention output is REQUEST HUMAN SUGGESTION. This requests concept review; it does not establish that a human corrected anything. ResNet internals remain opaque.

Concept order: pedestrian_present, vehicle_present, cyclist_present, road_clear, obstacle_close.

Current milestone: final evaluation and local demo completed. Read docs/FINAL_REPORT.md, docs/ABSTENTION.md and docs/IMPLEMENTATION_CHECKLIST.md. All future development stays on uncertainty-based-request-human-control unless the user instructs otherwise. Do not automatically commit, push, merge or modify Jay's branch.

Use the existing local Python 3.14 virtual environment and NVIDIA GPU. Run commands from the repository root with `.venv/Scripts/python.exe`. The buildless local demo also uses the existing Node installation to verify the exported tree. No new runtime packages are required.

Keep raw data, environments, checkpoints and generated run directories out of Git. Preserve source archives. Do not add CARLA, LiDAR, reinforcement learning, depth networks, new detectors or vehicle control.

Keep concepts-v1.0, eligibility-v1.0, actions-v1.0 and splits-v1.0 frozen. Read docs/CONCEPT_RULES.md, docs/CONCEPT_AUDIT.md, docs/DATASET_POLICY.md, docs/ACTION_POLICY.md, docs/ACTION_AUDIT.md and docs/SPLIT_POLICY.md before any separately versioned policy change. Preserve all 490 eligible IDs and the 342/74/74 sequence-grouped split. Invalid labels are not negative labels or uncertainty requests. Vehicle presence has no independent reference-policy effect.

The final test set has now been evaluated. Do not tune or select models, labels, corruption severities or thresholds on its outcomes. Preserve data/manifests/final_evaluation_lock.json and source model artifacts. The evaluator refuses changed source/environment hashes. Any later methodological revision requires a separately documented experiment; never silently refresh the lock to bypass a failure.

Development commands continue to reject test samples. Only the dedicated frozen final evaluator loads test photographs. Keep test images out of visual galleries. The local demo uses saved validation predictions and temporary manual suggestions; its original uncertainty result remains separate from hypothetical corrected classifications.

The selected abstention width is 0.03. Preserve it for all final clean/corruption comparisons. Record false requests and retained errors, not just coverage. Human suggestions are not automatically correct; annotation-simulated intervention is not a participant study or autonomous accuracy.

Report synthetic-target bias, fixed-region proxy semantics, learned-tree policy deviations, uncalibrated probabilities, and small class support. Validation/test have only three STOP examples each; validation has no vehicle negatives. Do not claim driving safety.
