# Experimental scene reasoning: calibrated candidate MRF

Vestra's hybrid detector outputs one class and one score per retained box.
This experiment asks a modest, falsifiable question: can the labels and spatial
proximity of *other* detections improve the estimated correctness of a proposed
box, compared with calibration alone?

It is an opt-in Python experiment. The existing GitHub Pages Studio, default
detector, raw model weights, NMS and tracker are unchanged. There is no trained
scene model in the repository: a useful model requires annotated target-domain
data. Do not interpret synthetic results as vision accuracy.

## Model

For candidate i, let X_i be 1 if the proposed box and class are correct under
a same-class, one-to-one match at a specified IoU threshold, and 0 otherwise.
First estimate a unary probability by fitting monotone Platt scaling on
annotated fitting scenes:

    q_i = sigmoid(a * logit(score_i) + b),  a >= 0
    P(X | detections) proportional to product_i Bernoulli(X_i; q_i)
                                      * product_(i,j) exp(lambda * L_ij[X_i, X_j])

Connect different-class candidates whose normalized center distance is at
most r (default 0.30). Nearest-first degree capping (default four neighbors)
limits correlated evidence and computational cost.

For each observed pair of proposed classes, accumulate a 2x2 table of matched
candidate correctness states using the same graph construction at fitting and
inference. Laplace-smooth the joint table with one pseudo-count per cell,
then estimate log-lift against independence:

    L_ij[u,v] = shrink * log(P(u,v) / (P(u) * P(v)))
    shrink = number_of_pairs / (number_of_pairs + min_support)

Pairs with fewer than min_support observations are neutral. Clip log-lift
to [-2, 2]. Lambda is a fixed, configurable strength in [0, 1] (default 0.7).
These are empirical factors, not semantic rules or estimates of world-level
object frequency.

We implement synchronous sum-product belief propagation with damping in
probability space and log-domain normalization. On trees this converges to
exact marginals (tested against exhaustive enumeration). Loopy graphs may
not converge; if they do not, the system returns the calibrated unaries.
With binary states the message computation is O(iterations * edges);
the initial graph construction is O(number_of_candidates^2).

An independent two-state HMM existence filter is also supplied for future
track-level experiments. It first predicts existence using a survival and
birth transition, then applies a likelihood ratio from a calibrated
observation and its reference prior. It deliberately does not alter SORT's
association or live tracking and must be reset for each independent track.

## Reproduce the pipeline without model weights

NumPy is the only dependency for this part. From the repository root:

    python -m pip install "numpy>=1.26"
    python tests/test_scene_reasoning.py -v
    python scripts/make_scene_fixture.py
    python scripts/scene_experiment.py fit outputs/scene-fixture/fit.json --out outputs/scene-fixture/model.json
    python scripts/scene_experiment.py evaluate outputs/scene-fixture/heldout.json --model outputs/scene-fixture/model.json --out outputs/scene-fixture/heldout-report.json
    python scripts/scene_experiment.py evaluate outputs/scene-fixture/shift.json --model outputs/scene-fixture/model.json --out outputs/scene-fixture/shift-report.json

The fixture generator explicitly creates synthetic outcomes: the first two
splits share a correlated relationship, and the final split reverses it. The
last report tests whether context becomes harmful under distribution shift.
These are implementation and stress checks rather than an empirical result
on photos. A negative result is valid; compare all three variants.

## Use genuinely annotated data

1. Run the existing detector at a fixed candidate threshold and export raw
   candidates, e.g. `python scripts/detect.py samples/bus.jpg --candidate-json --conf 0.15`.
   The candidate JSON keeps scores even before contextual rescoring. The raw
   candidate threshold and NMS configuration must be identical for all splits.
2. Use the same class IDs as `src/detection/labels.py`. Annotate every relevant
   object in each image, including objects the detector missed; ground-truth
   boxes use original-image xyxy coordinates.
3. Create independent fitting, development and final test manifests. Assign
   every frame from the same source video, burst, original scene or augmented
   derivative to the same group. **Never fit, tune or select hyperparameters
   on the final test set.** Group overlap is rejected by the evaluator; it
   cannot detect incorrectly assigned groups or near duplicates on its own.

Manifest schema (illustrative rows; coordinates are schematic):

```json
{
  "scenes": [
    {
      "image_id": "desk-01.jpg",
      "group": "office-session-01",
      "width": 640,
      "height": 480,
      "detections": [
        {"box": [40, 40, 220, 160], "class_id": 91, "score": 0.78},
        {"box": [220, 150, 360, 220], "class_id": 95, "score": 0.55}
      ],
      "truth": [
        {"box": [43, 42, 218, 161], "class_id": 91}
      ]
    }
  ]
}
```

Fit and evaluate with the same commands as the synthetic example, substituting
your own manifest paths. An individual scene like the one above is not enough
to train meaningful factors. Use enough independent scenes and report
effective support and class coverage. Treat a class pair that was not learned
as unknown, not impossible.

Use an already-fitted model to optionally score a new image:

    python scripts/detect.py samples/bus.jpg --conf 0.15 --scene-model outputs/scene-model.json --scene-threshold 0.5 --candidate-json

The resulting image uses the refined scores. The accompanying candidate JSON
contains the original boxes and scores, calibrated scores, context scores,
active edge count, iteration count and convergence flag. It cannot propose a
new box or change the predicted category.

## Experimental design

| Ablation | Question |
| --- | --- |
| Raw detector | Baseline confidence ranking and calibration |
| Monotone calibrated detector | Does ordinary calibration help? |
| Calibration + MRF | Does context add value beyond calibration? |

The JSON report includes candidate-level Brier score, log loss, ten-bin ECE,
and a reliability table (bin counts, average score, observed correctness),
plus micro AP, precision and recall at a fixed threshold. Candidate correctness
for calibration metrics is defined by matching in original raw-score order;
AP is recalculated with ranked matching for each variant. Since candidate
boxes and class IDs are fixed, the metrics assess rescoring only. Micro AP
pools classes; it is not standard macro mAP or COCO mAP across IoU thresholds.
Missing truth remains in the recall denominator. The report also records
graph activity, convergence failures and scoring latency excluding detection.

For a real study, collect different indoor environments, high/low illumination,
occlusions, and layouts unlike the fitting set. Compare separate held-out
scenes and include adverse cases (for example, genuinely unusual co-occurrence
patterns). Freeze the decision threshold and context strength on development
data, then run once on the final holdout. Report sample counts and negative
results. A later extension should add group-bootstrap confidence intervals,
class-specific AP and a detector with alternate-class logits.

## Limitations

Calibrated scores and MRF marginals are model-based estimates; they are not
guaranteed probabilities under domain shift. Pairwise factors can reinforce
mistakes, and pair-level statistics can be correlated across edges. The
degree cap, support shrinkage, strength limit and fallback mitigate some of
this but do not prove improved generalization. The current pipeline cannot
correct misclassified labels, recover proposals lost to NMS, or claim an
improvement on real imagery until tested. The experimental HMM is not wired
into the browser or tracker.

## Reference smoke-test run (synthetic data, seed 17)

| Split | Variant | Micro AP | Brier | ECE | NLL |
| --- | --- | ---: | ---: | ---: | ---: |
| Correlated heldout | Raw | 0.8032 | 0.2297 | 0.1643 | 0.6991 |
| Correlated heldout | Calibrated | 0.8032 | 0.2068 | 0.0826 | 0.6062 |
| Correlated heldout | MRF | 0.8243 | 0.1927 | 0.0769 | 0.5771 |
| Shifted heldout | Raw | 0.7879 | 0.2711 | 0.2600 | 0.8009 |
| Shifted heldout | Calibrated | 0.7879 | 0.2068 | 0.1198 | 0.6026 |
| Shifted heldout | MRF | 0.6959 | 0.2432 | 0.1131 | 0.6884 |

The constructed shift deliberately reverses the relationship used in fitting:
the MRF's worse ranking on that split is a warning about context dependence,
not a statement about the accuracy of the deployed Vestra vision models.
