@abstract
Image classifiers can produce a category without showing which scene properties led to it. We study whether an explicit set of concepts makes a small road-scene classifier easier to inspect and correct. A pretrained ResNet18 predicts five binary concepts. A shallow decision tree maps them to synthetic STOP, SLOW and GO categories. We compare three concept-training variants with a direct ResNet18 classifier on the same sequence-grouped Cityscapes subset. Of 500 selected images, 490 have complete labels and are split into 342 training, 74 validation and 74 test examples. On the held-out test set, the balanced concept model and the direct classifier both reach 86.49% accuracy, but their macro F1 scores are 0.5859 and 0.3092. The direct model predicts only SLOW. A simulated single-concept correction fixes eight of ten initial errors but creates four new errors, giving 91.89% assisted accuracy. An uncertainty rule selected on validation requests human suggestions for nine test examples, yet slightly increases the error rate among retained predictions. Strong blur reduces concept-pipeline accuracy to 54.05%. The work demonstrates an inspectable and correctable interface, while also showing that interpretable structure and uncertainty requests do not guarantee reliable classification or driving safety.

@keywords
Concept bottleneck models, interpretable classification, human suggestions, selective prediction, robustness, road scenes.

## I. INTRODUCTION

A classifier assigns an input to a category. For images, the input is a grid of pixel values. A network can learn categories named STOP, SLOW and GO when photographs are paired with those labels. These names specify the teaching targets; they do not give the network an understanding of driving.

We study road-scene classification, not a system that steers or brakes. Target categories come from rules applied to annotations. A correct prediction means agreement with those rules, not a correct real-world driving response.

Our image model is ResNet18, a residual neural network with 18 layers in its standard naming convention [1]. It learns visual features: numerical patterns useful for recognizing image content. A pretrained model starts with weights already learned from a large image collection. This gives our small experiment a useful starting point. We use road photographs and existing pixel annotations from Cityscapes [2].

The central design is a concept bottleneck model [3]. Instead of producing a category immediately, ResNet predicts five named properties: pedestrian presence, vehicle presence, cyclist presence, road clearance and a close-obstacle proxy. A separate decision tree uses only these properties. A decision tree is a short sequence of questions whose answers lead to a category. The concept outputs form a bottleneck because no other image features are passed to the tree.

Fig. 1 contrasts this design with the direct classifier. The intermediate concept values provide a place to inspect mistakes. For example, a GO prediction may follow from a missed cyclist. A reviewer can change the cyclist concept and trace the effect through the same tree. This is more informative than seeing a category alone, although it does not expose every calculation inside ResNet.

{{figure:01_pipeline|Fig. 1. Two separately trained classifiers. The direct model produces category probabilities. The concept model exposes five estimates before a separate tree assigns a category. Both receive photographs; neither controls a vehicle.}}

We ask three research questions. First, how does concept-based classification compare with direct classification on the same examples? Second, does correcting a concept repair the final category, and can it also cause harm? Third, can a simple uncertainty rule reduce errors among automatic predictions, including when image quality worsens?

The contribution is a controlled coursework study: reproducible labels, shared splits, a readable tree, a direct baseline, concept corrections, uncertainty requests and corruption tests. A local demonstration lets reviewers inspect predictions and try suggestions.

The request output is REQUEST HUMAN SUGGESTION. It asks a person to review uncertain concepts. This clarifies the deferral idea in the original proposal: the prototype performs classification, so no physical control is transferred. A request is not counted as a correct prediction and does not mean that a person has resolved the error.

## II. RELATED WORK

### A. Visual recognition and annotated road scenes

He et al. introduced residual learning to make deep image networks easier to optimize [1]. Residual connections provide shortcut paths through the network. We use the established ResNet18 architecture as a feature extractor and adapt its output layer to our targets. We do not propose a new network or treat residual connections themselves as an explanation mechanism.

Cityscapes supplies road-scene photographs with detailed semantic annotations [2]. Semantic annotation assigns category IDs to pixels, such as road, person or car. This enables us to derive concept targets without drawing new object labels by hand. Our use of the dataset is different from its standard segmentation task: we predict five image-level properties and a rule-generated category rather than a class for each pixel.

### B. Concepts and intervention

Koh et al. studied models whose predictions pass through supervised, human-understandable concepts [3]. Their formulation supports intervention: replacing a predicted concept value and propagating the change to the final prediction. Our implementation follows this general idea but uses binary concepts and a separately fitted shallow tree. It therefore offers a particularly simple final decision path.

An editable concept need not affect the output: our tree never queries vehicle presence. We measure correction effects instead of assuming they help. Feedback comes from annotations, not human participants.

### C. Selective prediction and calibration

Selective prediction allows a classifier to withhold an automatic answer, an action called abstention. Geifman and El-Yaniv's SelectiveNet learns prediction and rejection jointly [4]. We use a much smaller mechanism: after training, a fixed rule checks how close selected concept probabilities are to 0.5. The width of this uncertainty band is selected using validation data. This is not an implementation of SelectiveNet's learned rejection architecture.

Guo et al. showed that neural-network probability estimates can be poorly calibrated [5]. Calibration means that predicted probabilities agree with observed frequencies of correctness. An estimate of 0.9 is not automatically a dependable 90% confidence statement. Our models have not undergone a calibration procedure. We therefore evaluate the request rule empirically and avoid treating its probability margins as safety guarantees.

### D. Robustness and understandable models

Hendrycks and Dietterich benchmarked performance under common image corruptions and perturbations [6]. Their work motivates testing degraded inputs rather than reporting clean-image accuracy alone. We use a small custom set of blur, darkness and noise conditions. The study is not an ImageNet-C benchmark, and its severity values should not be compared directly with standardized corruption scores.

Rudin argues for models whose decisions can be understood directly in important applications [7]. Our final tree has this property in a limited sense: the questions leading to a category are visible. However, the image-to-concept network remains complex. The project thus studies an interpretable interface within a larger system, not a claim that the complete neural network is transparent.

## III. DATASET AND LABEL CONSTRUCTION

### A. Subset and existing annotations

We selected 500 matched Cityscapes photographs and semantic masks using seed 42: 400 from the official training portion and 100 from the official validation portion. The masks are original-resolution label-ID images. They are not the coloured overlays shown in the visual audit. Class definitions follow the official Cityscapes mapping [8].

The original images are 2048 by 1024 pixels. Our code counts mask IDs, measures fixed regions and checks rider–bicycle geometry. A concept value of 1 means its rule is satisfied; 0 means it is not. Missing annotation information is kept separate from 0.

Fig. 2 separates the sources of supervision from normal prediction. The photograph is the input to ResNet. Annotation-derived concepts are teaching answers during training and reference answers during evaluation. ResNet does not receive the annotation mask when predicting a new example. The boxes in the earlier audit were visual aids generated from regions or annotation components, not detections produced by ResNet.

{{figure:02_labels|Fig. 2. Label construction and supervision. Existing pixel labels are reduced to five targets and then to synthetic categories. At ordinary prediction time, the concept model receives the photograph only.}}

### B. Five concept rules

Pedestrian presence is positive when person pixels, ID 24, cover at least 0.01% of the full image. Vehicle presence uses the combined pixels for car, truck, bus, train and motorcycle, IDs 26, 27, 28, 31 and 32, with the same threshold. At the source resolution, at least 210 pixels are required. These are whole-image rules: a distant or parked vehicle can make vehicle presence positive.

Cyclist presence requires an associated rider component and bicycle component. A component is a connected group of pixels, using eight-neighbour connectivity. Each component must cover at least 0.01% of the full image. Their horizontal boxes must overlap by at least 25% of the narrower box. The rider's vertical centre must be above the bicycle's centre, and the vertical gap must be no more than 3% of image height. This is a geometric proxy, not an instance detector. A parked bicycle alone is not a cyclist.

The road region covers horizontal coordinates 35–65% and vertical coordinates 50–90% of the image. The near region uses the same horizontal interval and vertical coordinates 65–90%. Boundaries are rounded down and used as half-open array slices. These fixed rectangles approximate a central forward view; they do not track a lane or estimate distance.

Road clearance is positive if at least 60% of valid road-region pixels are road and fewer than 1% are traffic obstacles. Close-obstacle presence is positive if traffic obstacles cover at least 5% of valid near-region pixels. Traffic obstacles include person, rider, the listed vehicle classes and bicycle. They do not include every possible obstruction, such as arbitrary debris.

Valid pixels are those in Cityscapes' 19 non-ignored semantic classes. Ego-vehicle and ignored classes are removed from the regional denominators. If fewer than half of a region's pixels are valid, its concept is left missing and an audit reason is recorded. Ten images have incomplete labels and are excluded from the supervised experiment; their original annotations and exclusion reasons are retained.

### C. Synthetic category policy

The category targets are generated in priority order. If obstacle_close is 1, the target is STOP. Otherwise, a pedestrian, a cyclist or road_clear equal to 0 gives SLOW. All remaining examples receive GO. Vehicle presence does not independently change the target because it includes vehicles anywhere in the image.

The policy omits traffic lights, motion, speed and braking distance. Its categories are not expert driving labels. Because targets come from concepts, supplying correct concepts is a favourable reference condition, a dependency that matters when interpreting intervention results.

### D. Eligibility, inspection and splits

All five concepts must be valid for an image to enter the first experiment. This leaves 490 eligible images. Both model types use exactly the same eligible IDs and experimental assignments. The split groups images by recording sequence, so a sequence never crosses training, validation and test.

The inspection registry combines 20 setup previews and 30 concept-audit examples. After deduplication, 49 directly inspected images span 45 sequences. All eligible images in those inspected sequences are assigned to training. A sequence-grouped optimizer then targets 70/15/15 proportions while satisfying minimum category counts. The result is shown in Table I. Original Cityscapes split names remain metadata; our pooled pilot is not the official benchmark protocol.

{{table:dataset|TABLE I. FROZEN EXPERIMENTAL SPLITS AND CATEGORY SUPPORT}}

Training fits the models. Validation selects checkpoints and the uncertainty width. Test measures performance after these choices are frozen. The 74 test photographs were restored and decoded only after the final protocol was fixed. They are excluded from the demonstration gallery and from subsequent rule refinement.

## IV. PROPOSED METHOD

### A. Image-to-concept prediction

Each photograph is resized without cropping to 224 pixels high by 448 pixels wide. Pixel values are scaled to [0,1] and normalized with the existing ImageNet mean and standard deviation. Keeping the full scene avoids removing objects that contributed to whole-image labels. No augmentation is used in these initial experiments.

We replace ResNet18's final layer with five outputs in a fixed order: pedestrian_present, vehicle_present, cyclist_present, road_clear and obstacle_close. Each output score is passed through a sigmoid function to obtain an estimate between 0 and 1. The five estimates are independent, so several concepts may be positive together. This is multi-label classification.

A concept becomes 1 when its estimate is at least 0.5 and 0 otherwise. The threshold is fixed across all experiments. For example, estimates of 0.82 for pedestrian presence and 0.18 for cyclist presence become 1 and 0. These numbers are predictions about the scene; they are not annotation answers or measured physical quantities.

We train three versions. V1 freezes all feature-processing layers and learns only the new output layer. V2 also trains layer4, ResNet18's last feature block. This partial fine-tuning allows some visual features to adapt to road images. V3 uses the same trainable layers as V2 but balances positive and negative concept errors in the loss. All versions start from fresh IMAGENET1K_V1 weights, with the same seed-42 initialization of the five-output layer.

### B. Balanced concept loss

A loss is a number that measures disagreement between predictions and teaching targets. V1 and V2 use unweighted binary cross-entropy. V3 gives each outcome of a concept equal total influence across the training set. With N training examples and n+ positive examples for a concept, the positive weight is N/(2n+). The negative weight is N/(2n−), where n− is the negative count.

For each image and concept, binary cross-entropy is multiplied by the weight of that image's target value. The weighted values are averaged across all images and concepts in the batch. Counts and weights come from the complete training split only. A concept missing either outcome would cause a clear error rather than an undefined weight.

The training positive counts are 271 pedestrians, 325 vehicles, 107 cyclists, 209 clear roads and 10 close obstacles, out of 342 examples. Thus a close-obstacle positive receives weight 17.1 and a negative approximately 0.515. Balancing increases the importance of rare positives and rare negatives; it is not simply a rule that makes every positive more important. We measure additional false alarms as well as recovered positives.

### C. The shallow decision tree

We fit one scikit-learn decision tree using the 342 training images' annotation-derived binary concepts and synthetic category targets. The configured maximum depth is four, with Gini criterion, minimum leaf size one, no class weighting and random seed 42. The fitted tree has depth three and five leaves. It is reused unchanged for all concept-model comparisons.

Fig. 3 shows the actual learned questions, not the intended target policy drawn as a tree. If a pedestrian is predicted, the tree asks about a close obstacle. Otherwise, it asks about road clearance and then cyclist presence. Vehicle presence is never used. This makes the path readable and shows why vehicle-only interventions cannot change a category.

This tree is an approximation to a known rule-generated target, not a newly discovered driving policy. It disagrees with that policy on eight of the 32 possible binary concept combinations. All training STOP examples include pedestrian presence, which makes the learned dependency understandable but still undesirable. We preserve the tree to evaluate the actual pipeline rather than replacing it after seeing errors. A direct implementation of the reference rules would not require learning a tree.

### D. Direct classifier baseline

The direct baseline has the same ResNet18 backbone but a three-output final layer. Its classes are STOP=0, SLOW=1 and GO=2. A softmax converts its scores to probabilities that sum to one; the largest score determines the category. Unlike the concept model, it receives no concept labels as training targets or inputs.

{{figure:03_tree|Fig. 3. The saved learned tree. Its STOP branch requires pedestrian presence, unlike the reference policy, which assigns STOP whenever a close obstacle is present. Vehicle presence is not queried.}}

The direct model trains layer4 and its final layer with ordinary cross-entropy for category targets. It shares splits, preprocessing, epoch count and optimizer settings with V2 and V3. An always-SLOW baseline ignores images and exposes category imbalance.

### E. Simulated and manual concept intervention

An intervention replaces one or more predicted concept bits before running the same tree again. It changes the information supplied to the tree; it does not change the photograph, ResNet weights or saved probability estimates. We distinguish two uses. The experiment supplies annotation-derived answers to simulate correct feedback. The demonstration allows a person to make a suggestion that may or may not be correct.

The primary simulated procedure chooses the first incorrect concept in the fixed order obstacle_close, pedestrian_present, cyclist_present, road_clear, vehicle_present. This order is set before evaluating outcomes. It does not try several corrections and select the one that repairs the category. Every example is included, even when its original category is correct. If all concept bits are correct, nothing changes.

We also correct each concept independently, restarting from the original predictions for each trial, and evaluate replacing all concepts with annotation answers. The all-corrections condition is a reference, not a realistic autonomous prediction. The procedure assumes both a correct replacement value and knowledge of which concept is mistaken. Neither assumption has been tested with human participants.

### F. Requests for human suggestions

We monitor pedestrian, cyclist, road-clear and close-obstacle estimates on every image, regardless of the current tree path. Vehicle presence is excluded because the saved tree does not use it. For a vector of probabilities p, the uncertainty margin is the smallest value of |p−0.5| among the four monitored concepts. With a positive width w, a request is made when the margin is less than or equal to w. Width zero is a separate disabled baseline.

We test widths 0.01 through 0.50 in steps of 0.01. A candidate must retain at least 52 of the 74 validation images, meeting the 70% minimum. Among eligible candidates, selection minimizes the fraction of errors among retained predictions. Ties prefer greater coverage, then smaller width. Error fractions are compared exactly by their counts. The disabled baseline is allowed to win.

The selected width, 0.03, is frozen for clean and corrupted test inputs. Fig. 4 separates requesting feedback from editing a concept. A suggestion does not automatically resolve the original uncertainty result; rejection and correction are evaluated separately.

{{figure:04_suggestions|Fig. 4. Uncertainty requests and concept edits are separate mechanisms. The automatic rule may withhold a category. A manual suggestion or simulated annotation correction changes tree inputs only; it does not retrain ResNet or automatically resolve the request.}}

## V. EXPERIMENTAL SETUP AND METRICS

### A. Training and checkpoint selection

All neural experiments run for 20 epochs. An epoch is one pass through the training set. Training uses batch size 16, float32 precision, Adam, weight decay 0.0001 and seed 42. The output-layer learning rate is 0.001; trainable layer4 parameters use 0.0001. Earlier parameters remain frozen. BatchNorm running statistics, which summarize feature distributions, also stay frozen. Its affine parameters are trainable only inside layer4 when that block is enabled.

There is no cropping, augmentation, scheduling, early stopping or threshold tuning. Checkpoints are selected by the lowest mean validation loss; the earlier epoch wins a tie. V3 is selected using unweighted validation loss so that its selection criterion remains comparable with V2. Weighted validation loss is recorded only as a diagnostic. The selected epochs are 18 for V1, 3 for V2, 9 for V3 and 3 for the direct baseline.

Inference uses the saved checkpoints without further fitting. Before opening the test photographs, we regenerated all four models' validation probabilities and matched the saved values with maximum absolute difference zero. Configuration, source and artifact hashes were then recorded in a frozen evaluation manifest. Labels, splits and model files were not changed during final evaluation.

### B. Metrics and denominators

Accuracy is the number of correct categories divided by all evaluated examples. For one class, precision is the proportion of predicted positives that are correct, and recall is the proportion of actual positives recovered. F1 combines both as 2TP/(2TP+FP+FN), where TP is a true positive, FP a false positive and FN a false negative. Specificity is the proportion of actual negatives correctly rejected.

Macro F1 gives each class or concept equal weight rather than weighting it by frequency. This is essential here because 64 of 74 validation examples and 64 of 74 test examples are SLOW. A system can score 86.49% accuracy by predicting SLOW everywhere while missing every STOP and GO example. We therefore report per-class support and confusion counts alongside accuracy.

Undefined precision and recall are stored as null. Undefined concept F1 is also null, and concept macro F1 averages only defined concepts while recording their number. The established category metric convention sets undefined class F1 to zero and averages over all three categories. These conventions are applied consistently rather than silently changing across experiments.

Intervention success is the number of initially incorrect categories repaired divided by all initially incorrect categories. The denominator does not shrink when few examples receive a correction. We separately report initially correct categories that become wrong. Coverage is the number of retained automatic classifications divided by all examples. Retained error is the number of mistakes among those retained divided by their count. A human-suggestion request is neither a correct prediction nor an additional category for accuracy scoring.

STOP-to-GO and SLOW-to-GO counts describe particular disagreements with the synthetic policy. They are useful failure indicators, but they do not measure real-world collision risk. For selective evaluation, only non-abstained examples contribute to these counts. The number of accepted and rejected targets from each class is also retained in the results.

### C. Corruption protocol and verification

We apply six independent corruption conditions to all 74 test photographs: Gaussian blur with Pillow radius 1 or 2 pixels, darkness by RGB multiplication by 0.7 or 0.4, and Gaussian noise with standard deviation 0.03 or 0.08 on pixel values in [0,1]. Each change occurs after resizing and before normalization. Values are clipped to [0,1]. The same corrupted tensor is passed to the balanced model and direct model.

Noise seeds use seed 42, sample ID and condition. Targets remain unchanged. No corruption strength or threshold is adjusted after observing test results.

The saved verification report records 242 passing tests covering data integrity, training restrictions, metrics, interventions and corruptions. Two abstention runs and two final-evaluation runs produced byte-identical saved results and plots. Reproducibility does not establish statistical significance.

## VI. RESULTS

### A. Development results on validation

Table II reports validation results separately from test results. V1 has high category accuracy only because its downstream predictions are all SLOW. V2 improves some concept behavior but reduces category accuracy. V3 improves concept macro F1 to 0.7142 and category macro F1 to 0.6570, while still making one more category error than always-SLOW.

{{table:validation|TABLE II. VALIDATION RESULTS (74 IMAGES; NOT FINAL TEST ESTIMATES)}}

The V3 gain includes trade-offs. It identifies all three validation close-obstacle positives and six of 15 cyclist positives. Relative to V2, cyclist false positives rise from four to 15, and pedestrian false positives rise from nine to 16. Road-clear F1 decreases from 0.7037 to 0.6875. Thus the balanced loss improves some rare-positive detection while increasing false alarms; it does not improve every concept.

Later epochs also show overfitting, meaning that training performance improves while validation performance deteriorates. V3's selected epoch-9 unweighted validation loss is 0.3494, but its epoch-20 value is 0.6036. The selected checkpoint, not the final training epoch, supplies the reported predictions. No checkpoint was chosen using the subsequently reported F1 score.

### B. Clean held-out classification

Table III gives the final test comparison. V3 and the direct classifier both achieve 64 correct predictions out of 74, or 86.49%. Their behavior is different: V3 has macro F1 0.5859, whereas the direct model has 0.3092 and predicts only SLOW. The balanced model recognizes one of three STOP examples and two of seven GO examples, but also labels three SLOW examples as GO.

{{table:test|TABLE III. CLEAN TEST CATEGORY RESULTS (74 IMAGES)}}

Table IV shows target categories by row and predictions by column. V3 gains correct STOP and GO predictions but introduces errors among SLOW examples. Equal accuracy therefore hides different class coverage.

{{table:confusion|TABLE IV. BALANCED PIPELINE TEST CONFUSION COUNTS}}

None of the clean-test STOP examples becomes GO, but two become SLOW. Zero STOP-to-GO errors must therefore not be read as perfect STOP recognition. With only three STOP targets, each additional error changes recall by one third. We report counts rather than treating this pilot as a precise estimate of performance on rare cases.

### C. Concept recognition on test

Table V reports the balanced model's five concepts. Its concept macro F1 is 0.7041, compared with 0.5235 for V1 and 0.5585 for V2. The balanced model detects nine of 25 cyclists and one of three close obstacles. The close-obstacle result is weaker than validation, where it detected all three positives. That change illustrates the uncertainty created by very small class counts.

{{table:concepts|TABLE V. BALANCED MODEL TEST CONCEPT METRICS}}

Vehicle F1 is high, but there are only two vehicle-negative test examples and no vehicle-negative validation examples. The result cannot support a broad claim of vehicle discrimination. Pedestrian recall is high at 49/53, while specificity is only 7/21: the model still reports pedestrians on many images whose annotation-derived pedestrian label is negative.

### D. Benefits and harms of intervention

The balanced pipeline initially makes 11 validation category errors and ten test errors. The primary correction procedure fixes ten validation errors but harms two originally correct examples, giving 71/74 assisted accuracy. On test, it supplies one correction to 46 images, fixes eight initial errors, leaves two unresolved and causes four new errors. The final count is 68/74, or 91.89% assisted accuracy. Test intervention success is 8/10 = 80%, not 8/46.

{{table:intervention|TABLE VI. TEST INTERVENTION RESULTS; SUCCESS DENOMINATOR = 10 INITIAL ERRORS}}

The main improvement is a net gain of four correct test categories, not eight, because new errors matter. Correcting every concept gives 74/74 agreement with the synthetic policy. This is a reference condition that supplies the same kind of concept information used to generate targets; it is not autonomous image-classification accuracy.

The validation example bremen_000245_000019 illustrates a useful edit: replacing a false pedestrian prediction with 0 changes SLOW to the reference GO category. Another example, bremen_000199_000019, illustrates harm. Removing a false pedestrian prediction exposes a missed cyclist farther down the tree, changing a previously correct SLOW into GO. The replacement concept is correct in both cases. Whether the final category improves depends on the other predicted concepts and the tree path.

Independent vehicle corrections change no category because the tree ignores that concept. Independent cyclist corrections do not repair category errors in these saved trials, despite cyclist recognition being imperfect. Many examples do not reach the cyclist branch. This is a result about these paths and predictions, not evidence that cyclists are unimportant in road scenes.

### E. Uncertainty requests

Fig. 5 shows the validation selection curve. Width 0.03 retains 62 of 74 examples and requests suggestions for 12. It removes two errors and ten correct classifications, leaving nine errors. Retained error falls only slightly, from 11/74 = 14.86% without rejection to 9/62 = 14.52%. This is a marginal selection-set improvement.

{{figure:05_uncertainty|Fig. 5. Validation error among retained predictions versus automatic coverage. The dashed line marks the 70% requirement. Selection chooses width 0.03, retaining 62 examples with nine errors. The curve is used for selection, not presented as test performance.}}

On clean test images, the frozen rule requests suggestions for nine examples and retains 65. It rejects one error and eight correct predictions. Retained error becomes 9/65 = 13.85%, slightly worse than 10/74 = 13.51% without rejection. All three STOP targets remain accepted; one is classified STOP and two SLOW. The small validation benefit does not generalize to lower clean-test retained error.

{{table:selective|TABLE VII. VALIDATION SELECTION AND FROZEN CLEAN-TEST REJECTION}}

No human response to these requests was measured. Annotation-based intervention tests idealized feedback separately; it does not show that a deployed request would be resolved.

### F. Corrupted inputs

Table VIII and Fig. 6 report the fixed test stress conditions. Strong blur reduces balanced accuracy from 86.49% to 54.05%. Despite the additional errors, requests fall from nine on clean images to eight under strong blur. Strong noise yields 74.32% accuracy and one STOP-to-GO error that is not rejected. Requests fall to seven in that condition.

{{table:corruptions|TABLE VIII. CORRUPTED TEST INPUTS; BALANCED PIPELINE AND FIXED REQUEST RULE}}

{{figure:06_robustness|Fig. 6. Fixed corruption tests on the same 74 images. The direct classifier remains at 86.49% because it always predicts SLOW. The balanced pipeline loses accuracy, while its uncertainty rule does not consistently reduce coverage when errors increase.}}

Darkness at multiplier 0.4 produces 18 requests, but 17 of these reject originally correct predictions and only one rejects an error. Retained error is then 28.57%. The number of requests alone is therefore not a quality measure: a rule can ask more often while retaining a worse subset.

The direct model stays at 86.49% under every corruption by always predicting SLOW. This is majority-class stability, not evidence of recognizing degraded scenes.

## VII. DISCUSSION AND LIMITATIONS

### A. What became more understandable?

The interface exposes five predictions that a person can relate to the scene, and the tree shows exactly how those values lead to a category. A mistaken category can be examined as a concept error, a tree-mapping error or both. The local demonstration makes this chain visible without rerunning training. This is the practical interpretability benefit demonstrated by the project.

That benefit has limits. The concept names do not explain all internal ResNet features, and the names themselves rely on specific annotation rules. For instance, road_clear does not mean that every physically relevant part of a road is unobstructed. It means that a fixed image rectangle passes two pixel-fraction tests. A user who overlooks this definition could trust the concept more than the evidence allows.

The path explains the tree computation, not every internal cause of ResNet’s estimates. Editing a bit changes the classifier interface, not the physical scene.

### B. Synthetic targets and circularity

We designed the category policy ourselves. This is useful for a controlled study because the mapping is explicit, but it means that category performance measures agreement with a constructed target. The tree is trained to reproduce that mapping. If the sole aim were to execute the known policy, writing the rules directly would be simpler and would avoid learned deviations.

The remaining learning problem is recognizing concepts from photographs. All-corrections accuracy partly reflects the constructed link between concepts and targets; it is not independent evidence of trustworthy decisions.

### C. Uncertainty is not a guarantee

The selected margin rule is easy to explain and reproduce, but proximity to 0.5 is only a proxy for uncertainty. Weighted training, class imbalance and image corruption may all affect probability behavior. We did not measure calibration error or fit a calibration transformation. It would therefore be unsupported to state that a reported probability is a reliable likelihood of correctness.

The test results provide a concrete counterexample to the hoped-for benefit: retained error slightly increases on clean images. Under strong blur, many mistakes remain confident enough to be accepted. Strong noise produces an accepted STOP-to-GO mismatch. The result supports using the request mechanism as an observable experiment, but not claiming that it makes the classifier safe.

### D. Sample size, generalization and human feedback

The dataset is small and deliberately coursework-sized. Although sequence grouping reduces overlap between splits, all images come from one dataset family and a restricted visual setting. Only one training seed was used. The validation set was reused across several development experiments. Its best results should therefore not be interpreted as untouched estimates of generalization.

Only three STOP examples are available in validation and three in test. Close-obstacle positives are equally scarce. A small change in count has a large effect on recall. We do not claim statistical significance, population-level safety rates or robustness beyond the specified conditions. The test set is now used and cannot serve as a fresh selection set for subsequent model changes.

Simulated feedback is also stronger than ordinary human suggestions. It assumes correct annotation-derived values and knowledge of which concept is wrong. Real reviewers may disagree about a concept, misunderstand a proxy or take time to respond. Our local page demonstrates the mechanics of editing concepts, not usability, response reliability or a human-subject evaluation. A future participant study would require a separate protocol.

## VIII. PROJECT STATUS AND PEER-REVIEW PRIORITIES

### A. Completed work

The dataset subset, label rules, inspection registry, eligibility decisions and shared splits are complete. The three concept models, direct classifier and saved decision tree have been trained and evaluated. Simulated intervention, validation-selected requests, final held-out comparison and six corruption conditions are complete. Their settings and results are saved with hashes for traceability.

The local webpage uses saved validation examples only. It displays the photograph, five probabilities, binary values, original tree path, original uncertainty request and direct-model category. A reviewer can suggest new concept values and see a revised tree path. Annotation answers can be revealed separately. Reset restores the original values. Browser checks cover these interactions and a mobile layout, and all 32 binary inputs agree between the exported JavaScript tree and Python.

### B. Draft work still in progress

This complete draft awaits peer feedback, author review and submission revisions. Implementation and evaluation are complete. No individual contribution claims are inferred from code history.

Reviewers should check whether synthetic categories are clearly distinguished from driving decisions, intervention harms receive fair attention, and the uncertainty discussion reflects the negative findings. Feedback on readability and unsupported claims is welcome.

### C. Future research beyond this submission

Future research could study independently motivated targets, broader data, several seeds, calibration and directly encoded rules. These require separately documented experiments; they are not unfinished tasks or changes made after seeing this test set.

## IX. CONCLUSION

The project builds a complete photograph-to-concept-to-category pipeline and evaluates what its explicit intermediate layer makes possible. The balanced concept model matches the direct model's 86.49% test accuracy but has higher macro F1 and recognizes some minority-class examples. Its concepts and tree paths expose errors that a reviewer can inspect. Simulated single-concept feedback improves test accuracy to 91.89%, while also causing four new mistakes.

The uncertainty and robustness findings are less favourable. The selected request rule does not reduce clean-test retained error, and confident mistakes remain under corruption. These outcomes limit any claim of improved reliability. The supported conclusion is that explicit concepts provide a useful interface for inspection and correction in this controlled classification task. They do not, by themselves, make ResNet fully transparent, guarantee correct categories or establish safe autonomous driving.

## REFERENCES

[1] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.

[2] M. Cordts et al., “The Cityscapes dataset for semantic urban scene understanding,” in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2016, pp. 3213–3223, doi: 10.1109/CVPR.2016.350.

[3] P. W. Koh et al., “Concept bottleneck models,” in Proc. 37th Int. Conf. Machine Learning, vol. 119, 2020, pp. 5338–5348. [Online]. Available: https://proceedings.mlr.press/v119/koh20a.html

[4] Y. Geifman and R. El-Yaniv, “SelectiveNet: A deep neural network with an integrated reject option,” in Proc. 36th Int. Conf. Machine Learning, vol. 97, 2019, pp. 2151–2159. [Online]. Available: https://proceedings.mlr.press/v97/geifman19a.html

[5] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in Proc. 34th Int. Conf. Machine Learning, vol. 70, 2017, pp. 1321–1330. [Online]. Available: https://proceedings.mlr.press/v70/guo17a.html

[6] D. Hendrycks and T. Dietterich, “Benchmarking neural network robustness to common corruptions and perturbations,” in Proc. Int. Conf. Learning Representations (ICLR), 2019. [Online]. Available: https://arxiv.org/abs/1903.12261

[7] C. Rudin, “Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead,” Nature Machine Intelligence, vol. 1, pp. 206–215, 2019, doi: 10.1038/s42256-019-0048-x.

[8] Cityscapes Dataset, “Semantic label definitions,” cityscapesScripts, helpers/labels.py. Accessed: Nov. 17, 2026. [Online]. Available: https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py
