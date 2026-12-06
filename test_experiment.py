import unittest

import numpy as np

from experiment import FRAMES, acquisition_ablation, clips, features, fit, tally


class ExperimentTests(unittest.TestCase):
    def test_second_view_only_fills_missing_values(self):
        first = np.zeros((1, FRAMES, 2))
        second = np.ones_like(first)
        first[0, :8, 0] = np.nan
        data = features(first, second)
        self.assertEqual(data[0, :4].tolist(), [1, 0, 0, 0])

    def test_fitted_model_is_not_constant_on_separable_examples(self):
        x = np.repeat(np.eye(3), 10, axis=0)
        y = np.tile(np.arange(3), (10, 1)).T.ravel()
        mean, scale, weights = fit(x, y)
        guess = (np.column_stack([(x - mean) / scale, np.ones(len(x))]) @ weights).argmax(axis=1)
        np.testing.assert_array_equal(guess, y)

    def test_abstention_is_not_counted_as_correct(self):
        self.assertEqual(tally(
            np.array([0, 1, 0]), np.array([0, 0, 0]),
            np.array([True, True, False]), np.array([False, True, False]),
        ), {"episodes": 3, "correct": 1, "wrong": 1, "abstained": 1, "requested_second_view": 1})

    def test_clips_are_deterministic_with_independent_occlusion(self):
        a, b, y = clips(17, 100, shifted=True)
        expected, _, target = clips(17, 100, shifted=True)
        np.testing.assert_array_equal(a, expected)
        np.testing.assert_array_equal(y, target)
        self.assertTrue(np.any(np.isnan(a) & ~np.isnan(b)))

    def test_acquisition_comparison_matches_budget_and_keeps_all_predictions(self):
        target = np.arange(10)
        retry = target < 3
        observed = np.zeros((10, FRAMES, 2))
        observed[:3, :4, 0] = np.nan
        result = acquisition_ablation(target, target + 1, target, retry, observed)
        for arm in result.values():
            self.assertEqual(arm, {
                "episodes": 10, "correct": 3, "wrong": 7, "abstained": 0,
                "requested_second_view": 3,
            })
        result = acquisition_ablation(target, target, target + (~retry), retry, observed)
        self.assertEqual(result["most_missing"]["wrong"], 0)
