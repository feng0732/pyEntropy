"""Tests for permutation conditional entropy and its streaming accumulator.

The reference values are checked against an independent brute-force encoder
(stable-argsort rank tuples + plain ``Counter``), a high-precision ``Decimal``
recomputation for the 1e-12 accuracy requirement, hand-counted transition
tables, and exhaustive/arbitrary batch partitions.
"""

import math
import unittest
from collections import Counter
from decimal import Decimal, getcontext
from itertools import pairwise

import numpy as np

from pyentrp import entropy as ent
from tests._entropy_test_data import PERM_ENTROPY_BANDT


def _brute_force_conditional_entropy(time_series, order, delay):
    """Independent reference implementation of H(P_{t+1} | P_t).

    Ordinal patterns are encoded as stable-argsort rank tuples (a different
    code path from the library's Lehmer encoder), transitions are counted with
    ``Counter`` and the entropy is summed directly from the probabilities.

    Returns
    -------
    h : float
        Conditional entropy in bits.
    pairs : Counter
        Mapping ``(current_rank_tuple, next_rank_tuple) -> count``.
    row_totals : Counter
        Source-pattern totals.
    patterns : list[tuple[int, ...]]
        One rank tuple per embedding window.

    """
    x = np.asarray(time_series, dtype=float)
    n_win = x.shape[0] - (order - 1) * delay

    patterns = []
    for i in range(n_win):
        window = x[i : i + (order - 1) * delay + 1 : delay]
        sorted_positions = np.argsort(window, kind="stable")
        ranks = np.empty(order, dtype=int)
        for rank, position in enumerate(sorted_positions):
            ranks[int(position)] = rank
        patterns.append(tuple(int(r) for r in ranks))

    pairs = Counter(pairwise(patterns))
    row_totals = Counter()
    for (current, _following), count in pairs.items():
        row_totals[current] += count

    total = sum(pairs.values())
    if total == 0:
        return 0.0, pairs, row_totals, patterns

    h = 0.0
    for (current, _following), count in pairs.items():
        p_given = count / row_totals[current]
        h -= (count / total) * math.log2(p_given)
    return h, pairs, row_totals, patterns


class TestHandCountedCases(unittest.TestCase):
    def test_discriminating_pair_same_permutation_entropy(self):
        # order=2 direction sequences with four ascending (id 0) and four
        # descending (id 1) windows: identical marginal frequencies, different
        # transition order.
        ordered = [0, 1, 2, 1, 0, 1, 0, 1, 0]
        alternating = [0, 1, 0, 1, 0, 1, 0, 1, 0]

        self.assertEqual(ent.permutation_entropy(ordered, order=2), 1.0)
        self.assertEqual(ent.permutation_entropy(alternating, order=2), 1.0)

        h_ordered = ent.permutation_conditional_entropy(ordered, order=2)
        h_alternating = ent.permutation_conditional_entropy(alternating, order=2)

        # Transition table of `ordered`: 0->0 x1, 0->1 x3, 1->0 x2, 1->1 x1.
        # H = (4/7) h(1/4) + (3/7) h(1/3) = 6/7 exactly.
        self.assertAlmostEqual(h_ordered, 6.0 / 7.0, delta=1e-12)
        self.assertLess(abs(h_ordered - 6.0 / 7.0), 1e-15)
        # Alternating directions make every row deterministic.
        self.assertEqual(h_alternating, 0.0)
        self.assertGreater(h_ordered, h_alternating)

        acc = ent.PermutationConditionalEntropy(order=2)
        acc.update(ordered)
        np.testing.assert_array_equal(acc.pattern_counts, np.array([4, 4]))
        np.testing.assert_array_equal(acc.transition_counts, np.array([1, 3, 2, 1]))
        self.assertEqual(list(acc.iter_transitions()), [(0, 0, 1), (0, 1, 3), (1, 0, 2), (1, 1, 1)])

    def test_bandt_fixture_exact_values(self):
        # ids order=2: [0, 0, 0, 1, 0, 1] -> H = 0.8 exactly.
        self.assertAlmostEqual(
            ent.permutation_conditional_entropy(PERM_ENTROPY_BANDT, order=2),
            0.8,
            delta=1e-15,
        )
        # ids order=3: [0, 0, 3, 2, 3] -> one ambiguous row of two equally
        # likely successors, weighted by 2/4 transitions -> H = 0.5 exactly.
        self.assertAlmostEqual(
            ent.permutation_conditional_entropy(PERM_ENTROPY_BANDT, order=3),
            0.5,
            delta=1e-15,
        )

    def test_constant_monotone_and_repeated_patterns(self):
        for series in (
            np.ones(100),
            np.arange(100.0),
            [1, 1, 1, 2, 2, 3, 3, 3],
            [5, 5, 5, 5, 5],
        ):
            with self.subTest(series=series):
                self.assertEqual(ent.permutation_conditional_entropy(series, order=3), 0.0)

    def test_order_one(self):
        x = np.random.default_rng(0).standard_normal(50)
        self.assertEqual(ent.permutation_conditional_entropy(x, order=1), 0.0)
        self.assertEqual(ent.permutation_conditional_entropy(x, order=1, normalize=True), 0.0)

    def test_too_short_and_empty_inputs(self):
        # Fewer than two windows means no transitions: report 0 rather than raising.
        self.assertEqual(ent.permutation_conditional_entropy([1.0], order=3), 0.0)
        self.assertEqual(ent.permutation_conditional_entropy([1, 2], order=2), 0.0)
        acc = ent.PermutationConditionalEntropy(order=3)
        acc.update(np.array([]))
        self.assertEqual(acc.n_samples, 0)
        self.assertEqual(acc.conditional_entropy(), 0.0)


class TestAccuracyAgainstIndependentReference(unittest.TestCase):
    def test_matches_brute_force_within_trillionth(self):
        cases = []
        for seed in range(8):
            rng = np.random.default_rng(100 + seed)
            x = rng.standard_normal(int(rng.integers(80, 500)))
            for order, delay in ((2, 1), (3, 1), (3, 2), (4, 1), (4, 3), (5, 1), (6, 1), (7, 1)):
                if x.shape[0] >= (order - 1) * delay + 2:
                    cases.append((x, order, delay))

        # Discrete values exercise the stable position tie-breaking convention.
        for seed in range(3):
            x = np.random.default_rng(500 + seed).integers(0, 5, size=400).astype(float)
            cases.append((x, 3, 1))
            cases.append((x, 4, 2))

        self.assertGreater(len(cases), 30)
        max_error = 0.0
        for x, order, delay in cases:
            with self.subTest(order=order, delay=delay, n=x.shape[0]):
                reference, _pairs, _rows, _patterns = _brute_force_conditional_entropy(x, order, delay)
                got = ent.permutation_conditional_entropy(x, order=order, delay=delay)
                error = abs(got - reference)
                max_error = max(max_error, error)
                # Requirement: error below one part per trillion (1e-12).
                self.assertLess(error, 1e-12)
                np.testing.assert_allclose(got, reference, rtol=1e-12, atol=1e-12)
        self.assertLess(max_error, 1e-12)

    def test_matches_50_digit_decimal_reference(self):
        getcontext().prec = 50
        x = np.random.default_rng(647).standard_normal(400)
        ln2 = Decimal(2).ln()
        for order, delay in ((3, 1), (4, 1), (3, 2), (5, 1)):
            with self.subTest(order=order, delay=delay):
                _h, pairs, row_totals, _patterns = _brute_force_conditional_entropy(x, order, delay)
                total = sum(pairs.values())
                expected_decimal = Decimal(0)
                for (current, _following), count in pairs.items():
                    row_total = row_totals[current]
                    p = Decimal(count) / Decimal(row_total)
                    expected_decimal -= (Decimal(count) / Decimal(total)) * (p.ln() / ln2)
                expected = float(expected_decimal)
                got = ent.permutation_conditional_entropy(x, order=order, delay=delay)
                self.assertLess(abs(got - expected), 1e-12)

    def test_normalized_range_and_scale(self):
        rng = np.random.default_rng(11)
        x = rng.standard_normal(2000)
        for order in (2, 3, 4, 5):
            raw = ent.permutation_conditional_entropy(x, order=order)
            normalized = ent.permutation_conditional_entropy(x, order=order, normalize=True)
            self.assertAlmostEqual(normalized, raw / math.log2(math.factorial(order)), delta=1e-15)
            self.assertGreaterEqual(normalized, 0.0)
            self.assertLessEqual(normalized, 1.0 + 1e-15)


class TestStreamingBatchEquivalence(unittest.TestCase):
    def _random_slices(self, x, rng, n_cuts):
        n = x.shape[0]
        cuts = sorted({0, n, *[int(c) for c in rng.integers(1, n, size=min(n_cuts, n - 1))]})
        return [x[start:end] for start, end in pairwise(cuts) if end > start]

    def _assert_partition_equals_whole(self, x, order, delay, batches, exact_entropy=True):
        whole = ent.permutation_conditional_entropy(x, order=order, delay=delay)
        acc = ent.PermutationConditionalEntropy(order=order, delay=delay)
        for batch in batches:
            acc.update(batch)

        self.assertEqual(acc.n_samples, x.shape[0])
        if exact_entropy:
            self.assertEqual(acc.conditional_entropy(), whole)
        else:
            self.assertAlmostEqual(acc.conditional_entropy(), whole, delta=1e-15)

        reference = ent.PermutationConditionalEntropy(order=order, delay=delay)
        reference.update(x)
        self.assertEqual(acc.n_patterns, reference.n_patterns)
        self.assertEqual(acc.n_transitions, reference.n_transitions)

        if acc._pattern_dense:
            np.testing.assert_array_equal(acc.pattern_counts, reference.pattern_counts)
        else:
            self.assertEqual(acc.pattern_counts, reference.pattern_counts)

        if acc._transition_dense:
            np.testing.assert_array_equal(acc.transition_counts, reference.transition_counts)
        else:
            self.assertEqual(acc.transition_counts, reference.transition_counts)
        return acc

    def test_arbitrary_partition_schemes(self):
        rng = np.random.default_rng(77)
        for seed in range(5):
            x = rng.standard_normal(int(rng.integers(120, 800)))
            for order, delay in ((2, 1), (3, 1), (3, 2), (4, 1), (5, 1), (6, 1)):
                keep = (order - 1) * delay
                n = x.shape[0]
                boundary_points = sorted({0, keep + 1, 2 * keep + 2, n // 3, 2 * n // 3, n})
                schemes = {
                    "one-sample": [x[i : i + 1] for i in range(n)],
                    "fixed-3": [x[i : i + 3] for i in range(0, n, 3)],
                    "fixed-13": [x[i : i + 13] for i in range(0, n, 13)],
                    "random-cuts": self._random_slices(x, np.random.default_rng(seed * 100 + order), 40),
                    "boundary-aligned": [x[start:end] for start, end in pairwise(boundary_points)],
                    "python-lists": [
                        list(batch) for batch in self._random_slices(x, np.random.default_rng(seed + 9), 20)
                    ],
                }
                for scheme_name, batches in schemes.items():
                    with self.subTest(seed=seed, order=order, delay=delay, scheme=scheme_name):
                        acc = self._assert_partition_equals_whole(x, order, delay, batches)
                        self.assertLessEqual(acc.tail.shape[0], keep)
                        if n >= keep:
                            np.testing.assert_array_equal(acc.tail, np.asarray(x, dtype=float)[-keep:])

    def test_exhaustive_contiguous_partitions_of_small_series(self):
        """Every cut set of a short series must match the whole-input result."""
        x = np.array([0.3, -1.7, 2.2, 0.0, 4.1, -0.5, 1.1, 3.3, -2.0, 0.9, 2.8, -0.4])
        n = x.shape[0]
        for order, delay in ((2, 1), (3, 1), (3, 2)):
            whole = ent.permutation_conditional_entropy(x, order=order, delay=delay)
            for mask in range(1 << (n - 1)):
                boundaries = [0]
                for gap in range(n - 1):
                    if mask & (1 << gap):
                        boundaries.append(gap + 1)
                boundaries.append(n)
                batches = [x[start:end] for start, end in pairwise(boundaries)]
                acc = ent.PermutationConditionalEntropy(order=order, delay=delay)
                for batch in batches:
                    acc.update(batch)
                self.assertEqual(acc.conditional_entropy(), whole, msg=f"mask={mask} order={order}")
                reference = ent.PermutationConditionalEntropy(order=order, delay=delay)
                reference.update(x)
                np.testing.assert_array_equal(acc.transition_counts, reference.transition_counts)

    def test_stream_function_accepts_batch_iterable(self):
        x = np.random.default_rng(3).standard_normal(1000)
        batches = [x[i : i + 7] for i in range(0, x.shape[0], 7)]
        streamed = ent.permutation_conditional_entropy_stream(batches, order=3)
        whole = ent.permutation_conditional_entropy(x, order=3)
        self.assertAlmostEqual(streamed, whole, delta=1e-15)

        list_batches = [list(b) for b in batches[:50]]
        h_lists = ent.permutation_conditional_entropy_stream(iter(list_batches), order=3)
        acc = ent.PermutationConditionalEntropy(order=3)
        for batch in list_batches:
            acc.update(batch)
        self.assertEqual(h_lists, acc.conditional_entropy())

    def test_sparse_pattern_path_partitions(self):
        # order=7 -> 5040 patterns, packed transition table exceeds the dense limit.
        rng = np.random.default_rng(21)
        x = rng.standard_normal(600)
        batches = self._random_slices(x, np.random.default_rng(22), 30)
        acc = self._assert_partition_equals_whole(x, 7, 1, batches, exact_entropy=False)
        self.assertFalse(acc._transition_dense)
        self.assertGreater(len(acc.transition_counts), 0)

    def test_huge_pattern_space_int64_overflow_path(self):
        # order=13 -> 13! patterns; packed keys a * 13! + b exceed int64, so the
        # accumulator must use arbitrary-precision Python dict keys.
        x = np.random.default_rng(41).standard_normal(90)
        self.assertFalse(ent.PermutationConditionalEntropy(order=13)._packed_int64_safe)
        whole = ent.permutation_conditional_entropy(x, order=13)

        acc = ent.PermutationConditionalEntropy(order=13)
        for batch in (x[:20], x[20:45], x[45:60], x[60:]):
            acc.update(batch)
        self.assertFalse(acc._transition_dense)
        self.assertEqual(acc.conditional_entropy(), whole)

        reference = ent.PermutationConditionalEntropy(order=13)
        reference.update(x)
        self.assertEqual(acc.transition_counts, reference.transition_counts)
        self.assertEqual(sum(count for _a, _b, count in acc.iter_transitions()), acc.n_transitions)

        # The independent rank-tuple reference must agree as well.
        reference_h, _pairs, _rows, _patterns = _brute_force_conditional_entropy(x, 13, 1)
        self.assertLess(abs(whole - reference_h), 1e-12)


class TestTailRetention(unittest.TestCase):
    def test_only_required_tail_is_retained(self):
        rng = np.random.default_rng(9)
        x = rng.standard_normal(500)
        for order, delay in ((3, 1), (3, 3), (4, 2)):
            keep = (order - 1) * delay
            acc = ent.PermutationConditionalEntropy(order=order, delay=delay)
            position = 0
            for size in (1, 2, 5, 1, 3, 100, 1):
                batch = x[position : position + size]
                position += size
                acc.update(batch)
                self.assertLessEqual(acc._tail.shape[0], keep)
                expected_tail = np.asarray(x[:position], dtype=float)[-keep:]
                np.testing.assert_array_equal(acc._tail, expected_tail)
                # The stored tail is an owned copy, not a view of a large batch.
                self.assertTrue(acc._tail.flags.owndata)

    def test_huge_single_batch_keeps_only_tail(self):
        big = np.random.default_rng(31).standard_normal(10000)
        acc = ent.PermutationConditionalEntropy(order=3, delay=1)
        acc.update(big)
        self.assertEqual(acc._tail.shape[0], 2)
        self.assertTrue(acc._tail.flags.owndata)
        np.testing.assert_array_equal(acc.tail, big[-2:])
        self.assertEqual(acc.n_patterns, big.shape[0] - 2)
        self.assertEqual(acc.n_transitions, big.shape[0] - 3)


class TestStreamingAPI(unittest.TestCase):
    def test_public_aliases(self):
        self.assertIs(ent.permutation_transition_entropy, ent.permutation_conditional_entropy)
        self.assertIs(ent.conditional_permutation_entropy, ent.permutation_conditional_entropy)
        for alias in (
            "StreamingPermutationConditionalEntropy",
            "PermutationConditionalEntropyStream",
            "PermutationEntropyStream",
            "PermutationTransitionAccumulator",
            "OnlinePermutationConditionalEntropy",
        ):
            self.assertIs(getattr(ent, alias), ent.PermutationConditionalEntropy)

    def test_method_aliases_call_and_chaining(self):
        x = np.random.default_rng(5).standard_normal(300)
        acc = ent.PermutationEntropyStream(order=3)
        self.assertIs(acc.add(x[:100]), acc)
        self.assertIs(acc.feed(x[100:200]), acc)
        self.assertIs(acc.push(x[200:250]), acc)
        self.assertIs(acc.append(x[250:280]), acc)
        self.assertIs(acc(x[280:]), acc)

        whole = ent.permutation_conditional_entropy(x, order=3)
        self.assertEqual(acc.conditional_entropy(), whole)
        self.assertEqual(acc.transition_entropy(), acc.conditional_entropy())
        self.assertEqual(acc.entropy(), acc.conditional_entropy())
        self.assertEqual(acc.compute(), acc.conditional_entropy())
        self.assertEqual(acc.result(), acc.conditional_entropy())

    def test_accumulated_permutation_entropy_matches_function(self):
        x = np.random.default_rng(8).standard_normal(1000)
        acc = ent.PermutationConditionalEntropy(order=3)
        for batch in np.array_split(x, 11):
            acc.update(batch)
        np.testing.assert_allclose(acc.permutation_entropy(), ent.permutation_entropy(x, order=3), rtol=1e-15)
        np.testing.assert_allclose(
            acc.permutation_entropy(normalize=True),
            ent.permutation_entropy(x, order=3, normalize=True),
            rtol=1e-15,
        )

    def test_statistics_and_iter_transitions(self):
        x = [0, 1, 2, 1, 0, 1, 0, 1, 0]
        acc = ent.PermutationConditionalEntropy(order=2)
        acc.update(x)
        stats = acc.statistics()
        self.assertEqual(stats["order"], 2)
        self.assertEqual(stats["delay"], 1)
        self.assertEqual(stats["n_motifs"], 2)
        self.assertEqual(stats["n_samples"], 9)
        self.assertEqual(stats["n_patterns"], 8)
        self.assertEqual(stats["n_transitions"], 7)
        self.assertEqual(stats["conditional_entropy"], acc.conditional_entropy())
        self.assertEqual(stats["permutation_entropy"], acc.permutation_entropy())
        self.assertEqual(sum(count for _a, _b, count in acc.iter_transitions()), 7)
        self.assertEqual(int(acc.pattern_counts.sum()), 8)

    def test_reset_clears_state(self):
        x = np.random.default_rng(13).standard_normal(200)
        acc = ent.PermutationConditionalEntropy(order=3)
        acc.update(x)
        first = acc.conditional_entropy()
        self.assertGreater(first, 0.0)
        acc.reset()
        self.assertEqual(acc.n_samples, 0)
        self.assertEqual(acc.n_patterns, 0)
        self.assertEqual(acc.n_transitions, 0)
        self.assertEqual(acc.conditional_entropy(), 0.0)
        acc.update(x)
        self.assertEqual(acc.conditional_entropy(), first)

    def test_repeated_feeds_are_additive(self):
        x = np.random.default_rng(17).standard_normal(500)
        acc_one = ent.PermutationConditionalEntropy(order=3)
        acc_one.update(x)
        acc_two = ent.PermutationConditionalEntropy(order=3)
        acc_two.update(x[:250])
        acc_two.update(x[250:])
        self.assertEqual(acc_two.conditional_entropy(), acc_one.conditional_entropy())
        np.testing.assert_array_equal(acc_two.transition_counts, acc_one.transition_counts)


class TestValidation(unittest.TestCase):
    def test_invalid_parameters(self):
        with self.assertRaises(TypeError):
            ent.permutation_conditional_entropy([1, 2, 3, 4], order=2.0)
        with self.assertRaises(TypeError):
            ent.permutation_conditional_entropy([1, 2, 3, 4], order=True)
        with self.assertRaises(ValueError):
            ent.permutation_conditional_entropy([1, 2, 3, 4], order=0)
        with self.assertRaises(ValueError):
            ent.permutation_conditional_entropy([1, 2, 3, 4], delay=0)
        with self.assertRaises(TypeError):
            ent.PermutationConditionalEntropy(order=3, delay=1.0)
        with self.assertRaises(TypeError):
            ent.permutation_conditional_entropy([1, 2, 3, 4], normalize=1)
        acc = ent.PermutationConditionalEntropy(order=3)
        with self.assertRaises(TypeError):
            acc.conditional_entropy(normalize="yes")

    def test_invalid_series(self):
        with self.assertRaises(ValueError):
            ent.permutation_conditional_entropy(np.ones((2, 2)), order=2)
        with self.assertRaises(ValueError):
            ent.permutation_conditional_entropy([1.0, np.nan, 2.0, 3.0, 4.0], order=2)
        with self.assertRaises(ValueError):
            ent.permutation_conditional_entropy([1.0, np.inf, 2.0, 3.0, 4.0], order=2)
        acc = ent.PermutationConditionalEntropy(order=2)
        with self.assertRaises(ValueError):
            acc.update([1.0, np.nan, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
