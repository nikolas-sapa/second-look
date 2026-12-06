<p align="center">
  <img src="assets/hero.svg" width="100%" alt="Animated instrument view of partial arm motion and Second Look's error comparison">
</p>

# Second Look

A small active-perception experiment for imitation learning: when part of a demonstrated arm motion is missing, should the policy infer the gesture anyway, or spend one more observation?

The answer is not “always look again.” Extra observations have a cost, and a confident wrong answer has a different cost. Second Look makes that tradeoff measurable instead of hiding it inside a motion model.

<p align="center">
  <img src="assets/method.svg" width="100%" alt="Diagram of the feature, confidence, second-observation, and dataset-split pipeline">
</p>

## Held-out result

The simulator generates 32-frame wrist-height traces for three gestures: lift the left arm, lift the right arm, or lift both. A softmax classifier is trained on 3,600 examples. All thresholds are chosen on 900 separate calibration examples. The reported test set contains 1,200 examples with shifted timing, noise, and dropout spans.

| policy | extra observations | correct | wrong | abstained |
|---|---:|---:|---:|---:|
| fixed peak heuristic, always answer | 0 | 963 | 237 | 0 |
| fixed peak heuristic, selective | 0 | 746 | 97 | 357 |
| learned first pass only | 0 | 1,057 | 143 | 0 |
| uncertainty-directed second pass, abstention allowed | 452 | 1,130 | 15 | 55 |
| uncertainty-directed second pass, forced to answer | 452 | 1,163 | 37 | 0 |
| most-missing-first second pass, forced to answer | 452 | 1,145 | 55 | 0 |
| seeded random second pass, forced to answer | 452 | 1,101 | 99 | 0 |

The forced-answer rows are the important comparison: every acquisition policy spends exactly 452 extra observations. Choosing those observations by model uncertainty produces 37 errors, not zero. But it is better than spending the same budget on the most occluded arm or on random clips.

## Run it

Requires Python 3.14 and NumPy.

```sh
python3.14 -m pip install -r requirements.txt
python3.14 experiment.py
python3.14 -m unittest -v
```

`experiment.py` prints the complete study as JSON. It is deterministic: the same seeds produce the same traces, splits, thresholds, and counts.

## What is actually learned

This is not a deep imitation model. The classifier uses deliberately inspectable features:

- mean wrist height in four time bins for each arm;
- the fraction of each bin that was observed;
- peak observed wrist height for each arm.

The second observation fills missing frames only. It never overwrites frames the first sensor already returned. Unobserved bins are represented with a constant plus explicit visibility features, so the model can distinguish “low wrist” from “not seen.”

The acquisition rule is simple: request another observation when first-pass confidence is below a calibration threshold. The experiment compares that rule against fixed heuristics and random selection under the same observation budget.

## Boundaries

This is simulated gesture recognition. It does not establish performance on human motion capture, camera geometry, balance, contact, torque control, or real robot hardware. The two passes are synchronized and have independent dropout; a real second camera view can fail for correlated reasons.

The useful artifact is the measurement shape: separate training, calibration, acquisition cost, abstention, and shifted-test error. Treat the exact counts as evidence about this synthetic task, not as a humanoid benchmark claim.

## Repository

```text
experiment.py       simulator, model, acquisition policies, study
test_experiment.py  determinism and negative-control tests
assets/             README graphics
requirements.txt    pinned NumPy dependency
```

## License

MIT. See [LICENSE](LICENSE).
