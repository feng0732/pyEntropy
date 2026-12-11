"""Regression tests for fuzzy entropy numerical stability at tight tolerance.

After tightening ``tolerance``, direct evaluation of the membership function
``exp(-(d / r) ** n)`` underflows every pair kernel to zero, so the old
implementation reported NaN even though the statistical definition still has a
finite (and well-defined) value. These tests lock in the log-domain recovery
and the required relative accuracy (1e-8), while preserving the parameter
conventions and the constant/short-sample boundary results.
"""

import math
import unittest
import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pyentrp import entropy as ent


def _log_phi_reference(x, length, count, tolerance, n):
    """Log mean similarity via a full pairwise Chebyshev-distance matrix."""
    if length == 1:
        return 0.0
    windows = sliding_window_view(x, length)[:count]
    centered = windows - np.mean(windows, axis=1, keepdims=True)
    distances = np.max(np.abs(centered[:, None, :] - centered[None, :, :]), axis=2) / tolerance
    upper = np.triu_indices(count, k=1)
    scaled = distances[upper]
    with np.errstate(over="ignore", invalid="ignore"):
        powers = np.power(scaled, n)
    log_sims = np.where(np.isfinite(powers), -powers, -np.inf)
    finite = np.isfinite(log_sims)
    if not np.any(finite):
        return -math.inf
    shift = float(np.max(log_sims[finite]))
    return shift + math.log(float(np.sum(np.exp(log_sims - shift)))) - math.log(log_sims.size)


def _fuzzy_en_reference(x, sample_length, tolerance, n):
    """Stable reference for the FuzzyEn definition with aligned vectors."""
    count = len(x) - sample_length
    log_phi_m = _log_phi_reference(x, sample_length, count, tolerance, n)
    log_phi_m1 = _log_phi_reference(x, sample_length + 1, count, tolerance, n)
    return log_phi_m - log_phi_m1


class TestFuzzyEntropyStability(unittest.TestCase):
    def test_tight_tolerance_random_signal_is_finite_and_accurate(self):
        """A signal the old code turned into NaN now matches the definition."""
        series = np.random.default_rng(5).standard_normal(70)
        std = float(np.std(series))
        # At r = 1e-3 * (0.2 * std) the direct kernel sum underflows entirely.
        tolerance = 1e-3 * 0.2 * std
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            got = ent.fuzzy_entropy(series, sample_length=2, tolerance=tolerance, n=2)
        expected = _fuzzy_en_reference(series, 2, tolerance, 2)
        self.assertTrue(np.isfinite(got))
        self.assertGreater(got, 0.0)
        np.testing.assert_allclose(got, expected, rtol=1e-8, atol=0.0)

    def test_progressively_tighter_tolerances_stay_finite(self):
        """The whole underflow regime is covered, not just one tolerance."""
        rng = np.random.default_rng(11)
        signal = (
            np.sin(2 * np.pi * 7 * np.linspace(0.0, 1.0, 160))
            + 0.05 * np.sin(2 * np.pi * 53 * np.linspace(0.0, 1.0, 160))
            + 0.01 * rng.standard_normal(160)
        )
        std = float(np.std(signal))
        for scale in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            with self.subTest(scale=scale):
                tolerance = 0.2 * std * scale
                got = ent.fuzzy_entropy(signal, sample_length=2, tolerance=tolerance, n=2)
                expected = _fuzzy_en_reference(signal, 2, tolerance, 2)
                self.assertTrue(np.isfinite(got))
                np.testing.assert_allclose(got, expected, rtol=1e-8, atol=0.0)

    def test_stability_across_dimension_and_exponent(self):
        """Recovery honors the unchanged meaning of m and n."""
        series = np.random.default_rng(21).standard_normal(150)
        std = float(np.std(series))
        for sample_length, n, scale in (
            (1, 2, 1e-4),
            (2, 1, 1e-5),
            (2, 2, 1e-4),
            (3, 4, 1e-2),
            (4, 0.5, 1e-5),
        ):
            tolerance = 0.2 * std * scale
            with self.subTest(sample_length=sample_length, n=n, scale=scale):
                got = ent.fuzzy_entropy(series, sample_length=sample_length, tolerance=tolerance, n=n)
                expected = _fuzzy_en_reference(series, sample_length, tolerance, n)
                self.assertTrue(np.isfinite(got))
                np.testing.assert_allclose(got, expected, rtol=1e-8, atol=0.0)

    def test_extreme_short_series_recovered_to_huge_finite_value(self):
        """The historical NaN fixture is a finite definition value in log form."""
        extreme = np.array([1.0, 1000.0, 100000.0, 10000000.0, 1000000000.0])
        got = ent.fuzzy_entropy(extreme, sample_length=1, tolerance=1e-12, n=2)
        expected = _fuzzy_en_reference(extreme, 1, 1e-12, 2)
        self.assertTrue(np.isfinite(got))
        self.assertGreater(got, 1e20)
        np.testing.assert_allclose(got, expected, rtol=1e-8, atol=0.0)

    def test_constant_signals_keep_exact_zero_boundary(self):
        """Constants still return exactly 0.0, including with a tiny tolerance."""
        self.assertEqual(ent.fuzzy_entropy(np.ones(60)), 0.0)
        self.assertEqual(ent.fuzzy_entropy([7.0] * 30, tolerance=1e-12), 0.0)
        self.assertEqual(ent.fuzzy_entropy(np.zeros(20), sample_length=3, tolerance=0.1, n=3), 0.0)

    def test_minimum_length_non_constant_sample_is_finite(self):
        """The shortest accepted series (length m + 2, one pair) still works."""
        series = [1.0, 3.0, 2.0, 5.0]
        got = ent.fuzzy_entropy(series, sample_length=2, tolerance=0.5, n=2)
        expected = _fuzzy_en_reference(np.asarray(series), 2, 0.5, 2)
        self.assertTrue(np.isfinite(got))
        np.testing.assert_allclose(got, expected, rtol=1e-10)

    def test_too_short_sample_still_raises(self):
        """The short-sample validation boundary is unchanged."""
        with self.assertRaises(ValueError):
            ent.fuzzy_entropy([1.0, 2.0, 3.0], sample_length=2)

    def test_ordinary_tolerance_statistics_unchanged(self):
        """Default/normal-tolerance outputs keep their established values."""
        signal = np.cos(np.linspace(start=0, stop=30, num=100))
        np.testing.assert_allclose(ent.fuzzy_entropy(signal, sample_length=2), 0.60045352, rtol=1e-5)
        series = np.random.default_rng(5).standard_normal(70)
        tolerance = 0.25 * float(np.std(series))
        got = ent.fuzzy_entropy(series, sample_length=2, tolerance=tolerance, n=2)
        expected = _fuzzy_en_reference(series, 2, tolerance, 2)
        np.testing.assert_allclose(got, expected, rtol=1e-10)

    def test_unrepresentable_entropy_still_warns_and_nans(self):
        """When log-kernels overflow too, the clear NaN boundary is retained."""
        extreme = [1.0, 1000.0, 100000.0, 10000000.0, 1000000000.0]
        with self.assertWarns(RuntimeWarning):
            result = ent.fuzzy_entropy(extreme, sample_length=1, tolerance=1e-300, n=2)
        self.assertTrue(np.isnan(result))


if __name__ == "__main__":
    unittest.main()
