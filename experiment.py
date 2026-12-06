"""Synthetic upper-body gesture recognition with one optional second view."""

import json

import numpy as np


GESTURES = np.array([[1, 0], [0, 1], [1, 1]])
FRAMES = 32


def clips(seed, n, *, shifted=False):
    rng = np.random.default_rng(seed)
    y = rng.integers(len(GESTURES), size=n)
    t = np.linspace(0, 1, FRAMES)[None, :, None]
    center = rng.uniform(0.37, 0.68, (n, 1, 1))
    width = rng.uniform(0.09 if shifted else 0.15, 0.29, (n, 1, 1))
    phase = (t - center) / width
    envelope = np.exp(-phase**2 / 2)
    rest = rng.uniform(-1.45, -0.8, (n, 1, 2))
    lift = rng.uniform(1.25, 2.6, (n, 1, 2)) * GESTURES[y, None, :]
    torso = rng.uniform(-0.22, 0.22, (n, 1, 1))
    elbow = rest + envelope * lift + torso
    wrist_height = 0.55 * np.sin(elbow) + 0.45 * np.sin(elbow - 0.30 * envelope)
    views = []
    for second in (False, True):
        view = wrist_height + rng.normal(0, 0.09 if shifted else 0.065, wrist_height.shape)
        for i in range(n):
            if rng.random() < (0.40 if second else 0.89):
                side = rng.integers(2)
                span = rng.integers(8, 31) if shifted else rng.integers(5, 25)
                start = rng.integers(FRAMES - span + 1)
                view[i, start:start + span, side] = np.nan
        views.append(view)
    return views[0], views[1], y


def features(observed, other=None):
    if other is not None:
        observed = np.where(np.isnan(observed), other, observed)
    valid = ~np.isnan(observed)
    bins = observed.reshape(len(observed), 4, FRAMES // 4, 2)
    seen = ~np.isnan(bins)
    means = np.nansum(bins, axis=2) / np.maximum(seen.sum(axis=2), 1)
    peak = np.max(np.where(valid, observed, -1.2), axis=1)
    fraction = seen.mean(axis=2)
    return np.column_stack([means.reshape(len(observed), -1), fraction.reshape(len(observed), -1), peak])


def fit(x, y):
    mean, scale = x.mean(axis=0), x.std(axis=0).clip(min=0.05)
    x = np.column_stack([(x - mean) / scale, np.ones(len(x))])
    target = np.eye(len(GESTURES))[y]
    w = np.zeros((x.shape[1], target.shape[1]))
    for _ in range(450):
        grad = x.T @ (softmax(x @ w) - target) / len(x)
        w -= 0.22 * (grad + 0.01 * w)
    return mean, scale, w


def softmax(logits):
    values = np.exp(logits - logits.max(axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


def learned(model, observed, other=None):
    mean, scale, w = model
    x = (features(observed, other) - mean) / scale
    probabilities = softmax(np.column_stack([x, np.ones(len(x))]) @ w)
    return probabilities.argmax(axis=1), probabilities.max(axis=1)


def heuristic(observed):
    peak = np.max(np.where(np.isnan(observed), -1.2, observed), axis=1)
    distance = ((peak[:, None, :] - np.where(GESTURES, 0.34, -0.74)) ** 2).sum(axis=2)
    ordered = np.sort(distance, axis=1)
    return distance.argmin(axis=1), ordered[:, 1] - ordered[:, 0]


def tally(actual, predicted, accepted, requested):
    return {
        "episodes": len(actual),
        "correct": int(np.sum(accepted & (actual == predicted))),
        "wrong": int(np.sum(accepted & (actual != predicted))),
        "abstained": int(np.sum(~accepted)),
        "requested_second_view": int(np.sum(requested)),
    }


def acquisition_ablation(actual, first, second, retry, observed):
    """Hold view budget fixed and remove abstention as a confound."""
    random_retry = np.zeros(len(actual), dtype=bool)
    order = np.random.default_rng(44).permutation(len(actual))
    budget = int(retry.sum())
    random_retry[order[:budget]] = True
    missing_retry = np.zeros(len(actual), dtype=bool)
    missing = np.isnan(observed).sum(axis=1).max(axis=1)
    missing_retry[order[np.argsort(-missing[order], kind="stable")[:budget]]] = True
    accepted = np.ones(len(actual), dtype=bool)
    return {
        name: tally(actual, np.where(mask, second, first), accepted, mask)
        for name, mask in (("random", random_retry), ("most_missing", missing_retry),
                           ("uncertainty", retry))
    }


def study():
    a, b, y = clips(11, 3600)
    model = fit(np.concatenate([features(a), features(a, b)]), np.tile(y, 2))
    ca, cb, _ = clips(22, 900)
    ta, tb, ty = clips(33, 1200, shifted=True)
    # Pick thresholds on calibration only. Realized test coverage may differ.
    cal_one = learned(model, ca)[1]
    once_floor = float(np.quantile(cal_one, 0.22))
    cal_retry = cal_one < once_floor
    retry_floor = float(np.quantile(learned(model, ca, cb)[1][cal_retry], 0.12))
    heuristic_floor = float(np.quantile(heuristic(ca)[1], 0.22))

    simple, simple_conf = heuristic(ta)
    first, first_conf = learned(model, ta)
    second, second_conf = learned(model, ta, tb)
    retry = first_conf < once_floor
    accepted = ~retry | (second_conf >= retry_floor)
    everyone = np.ones(len(ty), dtype=bool)
    nobody = ~everyone
    return {
        "scope": "synthetic two-arm kinematics; shifted timing and occlusion",
        "heuristic_always": tally(ty, simple, everyone, nobody),
        "heuristic_selective": tally(ty, simple, simple_conf >= heuristic_floor, nobody),
        "learned_always": tally(ty, first, everyone, nobody),
        "learned_one_view": tally(ty, first, ~retry, nobody),
        "learned_second_view": tally(ty, np.where(retry, second, first), accepted, retry),
        "matched_acquisition_no_abstention": acquisition_ablation(ty, first, second, retry, ta),
    }


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
