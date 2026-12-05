"""Small CPU checks of propagation, routing and source-recovery identities.

Requires only NumPy. No datasets, learned weights, downloads or training.
The depth checks evaluate positive scalar recurrences, independently of the
Boolean support audit and of the GPU scan implementations.
"""
import itertools
import math
import unittest
from collections import deque

import numpy as np
from numpy.polynomial import polynomial as poly


def staircase(length, margin=2):
    points = [(margin, margin + length // 2)]
    for step in range(length):
        i, j = points[-1]
        points.append((i + 1, j) if step % 2 == 0 else (i, j - 1))
    shape = (points[-1][0] + margin + 1, points[0][1] + margin + 1)
    mask = np.zeros(shape, bool)
    for point in points:
        mask[point] = True
    return points, mask


def local_mix(value, mask, radius):
    height, width = value.shape
    padded = np.pad(value, radius)
    result = np.zeros_like(value)
    for i in range(2 * radius + 1):
        for j in range(2 * radius + 1):
            result += padded[i:i + height, j:j + width]
    return result * mask


def phase(value, mask, signs=(1, 1), coupled=False):
    """Strict Roesser state; gates at the predecessor, injection ungated."""
    axes = tuple(i for i, sign in enumerate(signs) if sign < 0)
    value, mask = np.flip(value, axes), np.flip(mask, axes)
    h, v = np.zeros_like(value), np.zeros_like(value)
    if not coupled:
        for i in range(1, value.shape[0]):
            h[i] = .25 * mask[i - 1] * h[i - 1] + value[i - 1]
        for j in range(1, value.shape[1]):
            v[:, j] = .25 * mask[:, j - 1] * v[:, j - 1] + value[:, j - 1]
    else:
        height, width = value.shape
        for front in range(1, height + width - 1):
            rows = np.arange(max(0, front - width + 1), min(height, front + 1))
            cols = front - rows
            ok = rows > 0
            r, c = rows[ok], cols[ok]
            h[r, c] = mask[r - 1, c] * (.25 * h[r - 1, c] + .125 * v[r - 1, c]) + value[r - 1, c]
            ok = cols > 0
            r, c = rows[ok], cols[ok]
            v[r, c] = mask[r, c - 1] * (.25 * v[r, c - 1] + .125 * h[r, c - 1]) + value[r, c - 1]
    return np.flip(h + v, axes)


def block(value, mask, radius, kind, masked=True):
    u = local_mix(value, mask, radius)
    if kind == "axis":
        result = u + phase(u, mask) + phase(u, mask, (-1, -1))
    else:
        coupled = kind == "pair"
        forward = phase(u, mask, coupled=coupled)
        reverse = phase(forward * mask if masked else forward, mask, (-1, -1), coupled)
        result = u + forward + reverse
    return (value + result) * mask


def depth(length, radius, kind, masked=True):
    points, mask = staircase(length, radius + 2)
    value = np.zeros(mask.shape)
    value[points[0]] = 1
    if length == 0:
        return 0
    for layer in range(1, length + 1):
        value = block(value, mask, radius, kind, masked)
        value /= value.max()
        if value[points[-1]] > 0:
            return layer
    raise AssertionError("source never reached the target")


def pvalue(matrix, epsilon):
    return np.array([[poly.polyval(epsilon, entry) for entry in row] for row in matrix])


def pmatmul(left, right):
    result = [[np.zeros(1) for _ in right[0]] for _ in left]
    for i, row in enumerate(left):
        for j in range(len(right[0])):
            for k, entry in enumerate(row):
                result[i][j] = poly.polyadd(result[i][j], poly.polymul(entry, right[k][j]))
    return result


def valuation(entry):
    support = np.flatnonzero(np.asarray(entry) > 0)
    return int(support[0]) if support.size else math.inf


def entropy(p):
    p = np.asarray(p)
    positive = p > 0
    return -float(np.sum(p[positive] * np.log(p[positive])))


class PropagationChecks(unittest.TestCase):
    def test_explicit_sweep_classification(self):
        def acyclic(steps, dimension, side):
            nodes = list(itertools.product(range(side), repeat=dimension))
            degree, following = dict.fromkeys(nodes, 0), {x: [] for x in nodes}
            for x in nodes:
                for step in steps:
                    y = tuple(a + b for a, b in zip(x, step))
                    if y in degree:
                        following[x].append(y)
                        degree[y] += 1
            ready = deque(x for x in nodes if not degree[x])
            seen = 0
            while ready:
                x = ready.popleft()
                seen += 1
                for y in following[x]:
                    degree[y] -= 1
                    if not degree[y]:
                        ready.append(y)
            return seen == len(nodes)

        for dimension in range(1, 4):
            directions = [tuple(sign * int(i == j) for j in range(dimension))
                          for i in range(dimension) for sign in (-1, 1)]
            for bits in range(1 << len(directions)):
                steps = [step for i, step in enumerate(directions) if bits & (1 << i)]
                opposite = any(tuple(-v for v in step) in steps for step in steps)
                self.assertEqual(acyclic(steps, dimension, 3), not opposite)
        # Non-nearest stencils need a halfspace, not necessarily a coordinate orthant.
        self.assertTrue(acyclic([(1, 0), (-1, 2)], 2, 5))
        self.assertFalse(acyclic([(2, 0), (0, 2), (-1, -1)], 2, 5))

    def test_800_exact_depths(self):
        count = 0
        for length, radius in itertools.product(range(1, 41), range(4)):
            for kind, masked, constant in (
                ("axis", True, 1), ("uncoupled", True, 2),
                ("uncoupled", False, 4), ("pair", True, 2), ("pair", False, 4),
            ):
                self.assertEqual(depth(length, radius, kind, masked),
                                 math.ceil(length / (2 * radius + constant)),
                                 (length, radius, kind, masked))
                count += 1
        self.assertEqual(count, 800)
        self.assertEqual(depth(0, 0, "axis"), 0)

    def test_feature_stride_and_offsets(self):
        for length, stride in itertools.product(range(121), range(1, 13)):
            points, _ = staircase(length, 0)
            fine = np.array(points) - points[0] + (2 * stride, 4 * stride - 1)
            coarse = fine // stride
            changes = np.any(np.diff(coarse, axis=0) != 0, axis=1)
            trace = coarse[np.r_[True, changes]]
            expected = (length + 1) // (2 * stride) + length // (2 * stride)
            self.assertEqual(len(trace) - 1, expected)
            if expected:
                steps = np.diff(trace, axis=0)
                np.testing.assert_array_equal(steps[::2], np.tile((1, 0), ((expected + 1) // 2, 1)))
                np.testing.assert_array_equal(steps[1::2], np.tile((0, -1), (expected // 2, 1)))
        # Arbitrary offsets still have the exact coordinate-displacement length.
        for stride, offset in itertools.product(range(1, 8), range(7)):
            points, _ = staircase(39, 0)
            trace = (np.array(points) + offset) // stride
            changes = np.any(np.diff(trace, axis=0) != 0, axis=1).sum()
            self.assertEqual(changes, np.abs(trace[-1] - trace[0]).sum())

    def test_strict_phase_seed_and_image_boundary(self):
        for length in (5, 10, 19):
            points, mask = staircase(length, 0)
            value = np.zeros(mask.shape)
            value[points[0]] = 1
            # Here the matching orthant is second; it needs an actual seed.
            wrong = phase(value, mask, (-1, 1), True) * mask
            self.assertEqual(phase(wrong, mask, (1, -1), True)[points[-1]], 0)
            # A radius-1 local mix supplies it, even at the root's image boundary.
            mixed = local_mix(value, mask, 1)
            forward = phase(mixed, mask, (-1, 1), True) * mask
            self.assertGreater(phase(forward, mask, (1, -1), True)[points[-1]], 0)
            self.assertGreater(phase(value, mask, (1, -1), True)[points[-1]], 0)
        # A wall junction can have zero attenuation degree.
        value = np.array([[0., 1.], [0., 0.]])
        mask = np.array([[False, True], [True, False]])
        forward = phase(value, mask)
        self.assertEqual(phase(forward, mask, (-1, -1))[1, 0], 1)
        self.assertEqual(phase(forward * mask, mask, (-1, -1))[1, 0], 0)

    def test_polynomial_profile_and_minplus(self):
        first = [[[1., 0., 2.], [0., 3.]],
                 [[0., 1.], [2.]],
                 [[0.], [0., 0., 4.]]]
        second = [[[0., 2.], [1.], [0., 1.]],
                  [[3.], [0., 0., 2.], [1.]]]
        combined = pmatmul(second, first)
        for q, p in itertools.product(range(2), repeat=2):
            # Independently enumerate the state and attenuation degree of each path.
            enumerated = np.zeros(7)
            for k in range(3):
                for a, ca in enumerate(second[q][k]):
                    for b, cb in enumerate(first[k][p]):
                        enumerated[a + b] += ca * cb
            np.testing.assert_allclose(combined[q][p], poly.polytrim(enumerated), atol=0)
            kappa = min(valuation(second[q][k]) + valuation(first[k][p]) for k in range(3))
            self.assertEqual(valuation(combined[q][p]), kappa)
            for epsilon in (0, .001, .1, .8, 1):
                value = poly.polyval(epsilon, combined[q][p])
                total = poly.polyval(1, combined[q][p])
                self.assertLessEqual(value / total, epsilon ** kappa + 1e-14)
            eps = 1e-7
            self.assertAlmostEqual(poly.polyval(eps, combined[q][p]) / eps ** kappa,
                                   combined[q][p][kappa], delta=1e-4)
        for epsilon in (0, .03, .5, 1):
            np.testing.assert_allclose(pvalue(combined, epsilon),
                                       pvalue(second, epsilon) @ pvalue(first, epsilon))
        self.assertEqual(valuation([0., 0.]), math.inf)
        # Signed carriers obey the positive envelope, including cancellations.
        signed_first = [[np.array(entry) * (-1) ** (i + j) for j, entry in enumerate(row)]
                        for i, row in enumerate(first)]
        signed_second = [[np.array(entry) * (-1) ** j for j, entry in enumerate(row)]
                         for row in second]
        self.assertTrue(np.all(np.abs(pvalue(signed_second, .2) @ pvalue(signed_first, .2))
                               <= pvalue(combined, .2) + 1e-12))
        # Differentiate a gate branch: a small value need not give a small derivative.
        eps, step = 1e-4, 1e-7
        derivative = (7 * (eps + step) - 7 * (eps - step)) / (2 * step)
        self.assertAlmostEqual(derivative, 7)

    def test_gain_rigidity_and_sharp_isotropic_penalty(self):
        rng = np.random.default_rng(15)
        for dimension, transitions in itertools.product(range(2, 7), (0, 1, 3, 20, 50)):
            matrices = rng.normal(size=(transitions, dimension, dimension))
            matrices *= rng.uniform(.05, 5, size=(transitions, 1, 1))
            axes = rng.integers(dimension, size=transitions + 1)
            gains, probabilities, raw, distance = [], [], [], 0.
            for i, matrix in enumerate(matrices):
                column = matrix[:, axes[i]]
                gain = np.abs(column).sum()
                p = abs(column[axes[i + 1]]) / gain
                gains.append(gain)
                probabilities.append(p)
                raw.append(abs(column[axes[i + 1]]))
                desired = np.zeros(dimension)
                desired[axes[i + 1]] = np.sign(column[axes[i + 1]])
                distance += np.abs(column / gain - desired).sum()
            eta = float(np.prod(probabilities))
            np.testing.assert_allclose(np.prod(raw), np.prod(gains) * eta, rtol=3e-14, atol=0)
            deficit = sum(1 - p for p in probabilities)
            self.assertLessEqual(1 - eta, deficit + 1e-13)
            self.assertLessEqual(deficit, -math.log(eta) + 1e-13)
            self.assertAlmostEqual(distance, 2 * deficit)
            turns = sum(axes[i] != axes[i + 1] for i in range(transitions))
            optimal = []
            for i in range(transitions):
                if axes[i] == axes[i + 1]:
                    a, b = .37, 0.
                else:
                    a, b = 0., .51 / (dimension - 1)
                selected = a if axes[i] == axes[i + 1] else b
                optimal.append(selected / (a + (dimension - 1) * b))
            np.testing.assert_allclose(np.prod(optimal), float(dimension - 1) ** -turns, rtol=2e-14, atol=0)
        # Zero columns give zero transfer; unused columns need not route.
        zero = np.array([[0., 8.], [0., -3.]])
        self.assertEqual(np.abs(zero[:, 0]).sum(), 0)
        routed = np.array([[0., 8.], [-4., -3.]])
        self.assertEqual(abs(routed[1, 0]) / np.abs(routed[:, 0]).sum(), 1)
        near = np.array([.001, .998, -.001])
        self.assertAlmostEqual(np.abs(near - (0, 1, 0)).sum(), .004)

    def test_finite_softmax_and_selectivity_optimum(self):
        rng = np.random.default_rng(251)
        for dimension, transitions, delta in itertools.product((2, 3, 8), (1, 7, 256), (.1, .001, 1e-6)):
            retention_logit = math.log(2 * transitions / delta)
            margin = math.log(2 * (dimension - 1) * transitions / delta)
            weight = ((1 + math.exp(-retention_logit)) ** -1
                      * (1 + (dimension - 1) * math.exp(-margin)) ** -1) ** transitions
            self.assertGreaterEqual(weight, 1 - delta - 1e-12)
            exact_margin = math.log((dimension - 1) / math.expm1(-math.log1p(-delta) / transitions))
            eta = (1 + (dimension - 1) * math.exp(-exact_margin)) ** -transitions
            self.assertAlmostEqual(eta, 1 - delta, places=12)
            # Sharp joint retention/directional budget, including unequal allocations.
            optimal_a = -math.log(math.expm1(-math.log1p(-delta) / (2 * transitions)))
            optimal_m = optimal_a + math.log(dimension - 1)
            exact_weight = ((1 + math.exp(-optimal_a)) ** -1
                            * (1 + (dimension - 1) * math.exp(-optimal_m)) ** -1) ** transitions
            self.assertAlmostEqual(exact_weight, 1 - delta, places=12)
            a = rng.normal(size=transitions)
            a += optimal_a - a.mean()
            margin_values = rng.normal(size=transitions)
            margin_values += optimal_m - margin_values.mean()
            actual_log_weight = -np.logaddexp(0, -a).sum()
            actual_log_weight -= np.logaddexp(0, math.log(dimension - 1) - margin_values).sum()
            mean_budget = np.mean(a + margin_values)
            upper_log_weight = -2 * transitions * np.logaddexp(0, -(mean_budget - math.log(dimension - 1)) / 2)
            self.assertLessEqual(actual_log_weight, upper_log_weight + 1e-12)
            self.assertAlmostEqual(math.exp(upper_log_weight), 1 - delta, places=12)
        counts = np.array([[0, 3, 1], [2, 1, 2], [4, 0, 1]])
        proposal = np.array([[.1, .7, .2], [.2, .3, .5], [.6, .1, .3]])
        path_logloss = -np.sum(counts * np.log(proposal))
        bound, excess = 0., 0.
        for n, proposed in zip(counts, proposal):
            total = n.sum()
            p = n / total
            nonzero = n > 0
            bound += total * entropy(p)
            excess += total * np.sum(p[nonzero] * np.log(p[nonzero] / proposed[nonzero]))
        self.assertAlmostEqual(path_logloss, bound + excess)
        self.assertGreater(excess, 0)
        optimal = counts / counts.sum(axis=1, keepdims=True)
        support = counts > 0
        self.assertAlmostEqual(-np.sum(counts[support] * np.log(optimal[support])), bound)
        # A cue that fixes each next axis reduces conditional entropy to zero.
        self.assertGreater(bound / counts.sum(), 0)

    def test_source_recovery_and_gain_invariance(self):
        for sources in (1, 2, 5, 11):
            pooling = np.ones((1, sources)) / sources
            projection = np.linalg.pinv(pooling) @ pooling
            np.testing.assert_allclose(1 - np.diag(projection), 1 - 1 / sources, atol=1e-14)
        matrix = np.array([[1., 2., -1., 0.], [0., 1., 1., 2.], [2., 4., -2., 0.]])
        q = np.linalg.pinv(matrix) @ matrix
        identity = np.eye(4)
        np.testing.assert_allclose(q, q.T, atol=1e-14)
        np.testing.assert_allclose(q @ q, q, atol=1e-14)
        roundoff = 64 * np.finfo(float).eps * np.linalg.norm(matrix)
        np.testing.assert_allclose((identity - q) @ matrix.T, 0, atol=roundoff)
        np.testing.assert_allclose((identity - q) @ (identity - q).T, identity - q, atol=1e-14)
        self.assertAlmostEqual(np.trace(identity - q), 4 - np.linalg.matrix_rank(matrix))
        invertible = np.array([[2., 1., 0.], [0., -3., 1.], [1., 0., 4.]])
        np.testing.assert_allclose(np.linalg.pinv(invertible @ matrix) @ (invertible @ matrix), q, atol=1e-14)
        duplicate = np.concatenate((matrix, matrix[:1]), axis=0)
        np.testing.assert_allclose(np.linalg.pinv(duplicate) @ duplicate, q, atol=1e-14)
        wider = np.concatenate((matrix, [[0., 0., 0., 1.]]), axis=0)
        self.assertEqual(np.linalg.matrix_rank(wider), np.linalg.matrix_rank(matrix) + 1)
        # Full and singular interference: the Gaussian posterior has the stated covariance.
        variance = .7
        for covariance in (np.zeros((3, 3)), np.outer([1., 0., 2.], [1., 0., 2.]),
                           np.array([[2., .2, 0.], [.2, 1., .1], [0., .1, .5]])):
            feature_cov = variance * matrix @ matrix.T + covariance
            decoder = variance * matrix.T @ np.linalg.pinv(feature_cov)
            residual = variance * np.eye(4) - decoder @ (variance * matrix)
            np.testing.assert_allclose(variance * matrix.T - decoder @ feature_cov, 0, atol=2e-13)
            direct = (variance * (np.eye(4) - decoder @ matrix) @ (np.eye(4) - decoder @ matrix).T
                      + decoder @ covariance @ decoder.T)
            np.testing.assert_allclose(direct, residual, atol=2e-13)
            transformed_a = invertible @ matrix
            transformed_k = invertible @ feature_cov @ invertible.T
            transformed = variance * np.eye(4) - variance ** 2 * transformed_a.T @ np.linalg.pinv(transformed_k) @ transformed_a
            np.testing.assert_allclose(transformed, residual, atol=3e-13)
            if np.linalg.matrix_rank(covariance) == 3:
                inverse_form = np.linalg.inv(np.eye(4) / variance + matrix.T @ np.linalg.solve(covariance, matrix))
                np.testing.assert_allclose(inverse_form, residual, atol=2e-13)
                whitening = np.linalg.solve(np.linalg.cholesky(covariance), matrix)
                singular = np.r_[np.linalg.svd(whitening, compute_uv=False), 0.]
                self.assertAlmostEqual(np.trace(residual), np.sum(variance / (1 + variance * singular ** 2)))
        for features, dimension, turns in itertools.product((1, 3, 7), (3, 5), (0, 1, 5)):
            coefficient = .7 * float(dimension - 1) ** -turns
            sigma_squared = .09
            signal = np.full((features, 1), coefficient)
            posterior = np.linalg.inv(np.ones((1, 1)) / variance + signal.T @ signal / sigma_squared)[0, 0]
            sharp = variance / (1 + variance * features * .7 ** 2 / sigma_squared * float(dimension - 1) ** (-2 * turns))
            self.assertAlmostEqual(posterior, sharp)
        for c, variance, interference in itertools.product((.001, .4, 1, 8), (.3, 1, 5), (0., .2, 3)):
            expected = variance * interference / (c * c * variance + interference)
            for gain in (1e-8, .25, 1e8):
                measured = variance * (gain * gain * interference) / (
                    (gain * c) ** 2 * variance + gain * gain * interference)
                self.assertAlmostEqual(measured, expected)
        # A very small positive carrier can still copy an isolated source exactly.
        carrier = np.array([[1., 0., 0.], [.2, 1., 0.], [1e-25, .3, 1.]])
        source = np.array([[-.7, 1.], [0., 0.], [0., 0.]])
        result = carrier @ source
        np.testing.assert_allclose(result[:, 0] / result[:, 1], -.7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
