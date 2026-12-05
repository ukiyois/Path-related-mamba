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


def posterior_kl(p, q):
    """Finite-label relative entropy, including zero-probability faces."""
    p, q = np.asarray(p), np.asarray(q)
    positive = p > 0
    if np.any(q[positive] <= 0):
        return math.inf
    return float(np.sum(p[positive] * np.log(p[positive] / q[positive])))


def finite_posterior(keys, labels, weights, classes):
    """Conditional label law from explicit finite joint atoms."""
    counts = {}
    for key, label, weight in zip(keys, labels, weights):
        counts.setdefault(key, np.zeros(classes))[label] += weight
    probabilities = {key: value / value.sum() for key, value in counts.items()}
    return np.array([probabilities[key] for key in keys])


ORDER_INF = 10 ** 7


def order_local(value, radius):
    """Minimum attenuation order of a full local kernel, with clipped boundaries."""
    if not radius:
        return value.copy()
    height, width = value.shape
    padded = np.pad(value, radius, constant_values=ORDER_INF)
    result = np.full_like(value, ORDER_INF)
    for i, j in itertools.product(range(2 * radius + 1), repeat=2):
        np.minimum(result, padded[i:i + height, j:j + width], out=result)
    return result


def order_phase(value, derivative, gate, gate_derivative, signs=(1, 1), coupled=False):
    """Unroll strict value/tangent recurrences in the tropical product algebra."""
    flips = tuple(i for i, sign in enumerate(signs) if sign < 0)
    u, du, g, dg = [np.flip(x, flips) for x in (value, derivative, gate, gate_derivative)]
    h, v, dh, dv = [np.full_like(u, ORDER_INF) for _ in range(4)]
    if not coupled:
        for i in range(1, len(u)):
            h[i] = np.minimum(u[i - 1], g[i - 1] + h[i - 1])
            dh[i] = np.minimum.reduce((du[i - 1], g[i - 1] + dh[i - 1], dg[i - 1] + h[i - 1]))
        for j in range(1, u.shape[1]):
            v[:, j] = np.minimum(u[:, j - 1], g[:, j - 1] + v[:, j - 1])
            dv[:, j] = np.minimum.reduce((du[:, j - 1], g[:, j - 1] + dv[:, j - 1],
                                         dg[:, j - 1] + v[:, j - 1]))
    else:
        for front in range(1, sum(u.shape) - 1):
            rows = np.arange(max(0, front - u.shape[1] + 1), min(u.shape[0], front + 1))
            cols = front - rows
            for axis in (0, 1):
                keep = rows > 0 if axis == 0 else cols > 0
                r, c = rows[keep], cols[keep]
                x, y = (r - 1, c) if axis == 0 else (r, c - 1)
                arrived = np.minimum(h[x, y], v[x, y])
                darrived = np.minimum(dh[x, y], dv[x, y])
                state, dstate = (h, dh) if axis == 0 else (v, dv)
                state[r, c] = np.minimum(u[x, y], g[x, y] + arrived)
                dstate[r, c] = np.minimum.reduce((du[x, y], g[x, y] + darrived,
                                                  dg[x, y] + arrived))
    return tuple(np.flip(x, flips) for x in (np.minimum(h, v), np.minimum(dh, dv)))


def order_block(value, derivative, mask, radius, pairs, beta, coupled):
    old_value, old_derivative = value, derivative
    value, derivative = order_local(value, radius), order_local(derivative, radius)
    gate = (~mask).astype(np.int64)
    # All phases reuse gates from the original block input. Let their footprint
    # use the whole local kernel, so these are genuine additional tangent branches.
    input_derivative = order_local(old_derivative, radius)
    gate_derivative = np.minimum(ORDER_INF, input_derivative + gate)
    for _ in range(pairs):
        forward, df = order_phase(value, derivative, gate, gate_derivative, coupled=coupled)
        reverse, dr = order_phase(forward, df, gate, gate_derivative, (-1, -1), coupled)
        value = np.minimum.reduce((value, forward, reverse))
        derivative = np.minimum.reduce((derivative, df, dr))
    derivative = np.minimum(derivative, input_derivative + value)  # dynamic read-out
    charge = np.where(mask, 0, beta)
    return (np.minimum(old_value, np.minimum(ORDER_INF, value + charge)),
            np.minimum(old_derivative, np.minimum(ORDER_INF, derivative + charge)))


def oriented_staircase(length, delta, margin):
    points, mask = staircase(length, margin)
    if delta:
        mask = mask.T[::-1, ::-1]
        points = [(mask.shape[0] - 1 - c, mask.shape[1] - 1 - r) for r, c in points]
    return points, mask


def coarse_index(k, stride, origin, delta):
    row, col = origin[0] % stride, origin[1] % stride
    return ((row + (k + 1 - delta) // 2) // stride
            + (stride - 1 - col + (k + delta) // 2) // stride)


def coarse_cell_end(index, stride, origin, delta):
    row, col = origin[0] % stride, origin[1] % stride
    times = sorted((2 * (stride - row) - 1 + delta, 2 * (col + 1) - delta))
    return 2 * stride * (index // 2) + times[index % 2] - 1


def hierarchy_frontier(k, stride, radius, pairs, kind, origin, delta):
    """Closed prefix law; the caller certifies the required prefix/seed state."""
    index = coarse_index(k, stride, origin, delta)
    if kind == "axis":
        end = index + 2 * radius + 1
    else:
        row_time = 2 * (stride - origin[0] % stride) - 1 + delta
        col_time = 2 * (origin[1] % stride + 1) - delta
        coarse_delta = int(col_time < row_time)
        capacity = radius + 1 if kind == "masked" else radius + 3 * pairs - 1
        end = index + 2 * capacity - (index + coarse_delta) % 2
        if kind == 'masked' and radius == 0 and index == 0 and coarse_delta == 1:
            end = 0
    return coarse_cell_end(end, stride, origin, delta)


def phase_reach_profile(values, mask, signs=(1, 1), coupled=False):
    """Push input-label bitsets over the strict phase's explicit state edges."""
    states = [np.zeros(mask.shape, dtype=object) for _ in range(2)]
    sites = sorted(np.ndindex(mask.shape), key=lambda x: sum(s * v for s, v in zip(signs, x)))
    for x in sites:
        for axis, sign in enumerate(signs):
            y = list(x)
            y[axis] += sign
            if not 0 <= y[axis] < mask.shape[axis]:
                continue
            y = tuple(y)
            carried = states[axis][x] if not coupled else states[0][x] | states[1][x]
            states[axis][y] |= values[x] | (carried if mask[x] else 0)
    return states[0] | states[1]


def block_reach_profile(mask, radius, pairs, kind, coupled):
    """Exact Boolean transfer matrix, with one bit for every input grid cell."""
    basis = np.zeros(mask.shape, dtype=object)
    for index, x in enumerate(np.ndindex(mask.shape)):
        if mask[x]:
            basis[x] = 1 << index
    local = np.zeros(mask.shape, dtype=object)
    for x in np.ndindex(mask.shape):
        if mask[x]:
            for y in np.ndindex(mask.shape):
                if max(abs(a - b) for a, b in zip(x, y)) <= radius:
                    local[x] |= basis[y]
    out = local
    if kind == 'axis':
        out = out | phase_reach_profile(local, mask) | phase_reach_profile(local, mask, (-1, -1))
    else:
        for _ in range(pairs):
            forward = phase_reach_profile(out, mask, coupled=coupled)
            reverse = phase_reach_profile(forward * mask if kind == 'masked' else forward,
                                          mask, (-1, -1), coupled)
            out = out | forward | reverse
    return (basis | out) * mask


def port_standardized_optimum(supplies, reaches, difficulties):
    """Enumerate initial-port subsets, independently of a flow algorithm."""
    best = math.inf
    for bits in range(1 << len(supplies)):
        ports = {i for i in range(len(supplies)) if bits & (1 << i)}
        demand = sum(b for reached, b in zip(reaches, difficulties) if reached <= ports)
        if demand > 0:
            best = min(best, sum(supplies[i] for i in ports) / demand)
    return best


def terminal_flow(supplies, reaches, demands):
    """Bipartite augmenting-path flow, used as an independent cut-formula oracle."""
    ports, queries = len(supplies), len(demands)
    count, sink = ports + queries + 2, ports + queries + 1
    residual = np.zeros((count, count))
    for i, supply in enumerate(supplies):
        residual[0, 1 + i] = supply
    large = sum(supplies) + sum(demands) + 1
    for j, reached in enumerate(reaches):
        for i in reached:
            residual[1 + i, 1 + ports + j] = large
        residual[1 + ports + j, sink] = demands[j]
    tolerance = 64 * np.finfo(float).eps * large
    while True:
        previous = np.full(count, -1, dtype=int)
        previous[0] = 0
        ready = deque([0])
        while ready and previous[sink] < 0:
            u = ready.popleft()
            for v in np.flatnonzero(residual[u] > tolerance):
                if previous[v] < 0:
                    previous[v] = u
                    ready.append(v)
        if previous[sink] < 0:
            break
        amount, node = math.inf, sink
        while node:
            parent = previous[node]
            amount = min(amount, residual[parent, node])
            node = parent
        node = sink
        while node:
            parent = previous[node]
            residual[parent, node] -= amount
            residual[node, parent] += amount
            node = parent
    return residual[1 + ports:sink, 1:1 + ports].T.copy()


def visit_flow(supplies, entries, adjacency, demands):
    """Independent lower-bound circulation for non-consuming spatial read-outs.

    The returned node/edge flows realize a routed policy if the auxiliary maximum
    flow saturates every balance edge. No antichain formula is used here.
    """
    ports, nodes = len(supplies), len(demands)
    root, sink = ports + 2 * nodes, ports + 2 * nodes + 1
    source, target = sink + 1, sink + 2
    residual = np.zeros((target + 1, target + 1))
    original = np.zeros_like(residual)
    balance = np.zeros(target + 1)
    large = float(sum(supplies) + sum(demands) + 1)
    edges = []

    def edge(u, v, lower=0., upper=large):
        residual[u, v] += upper - lower
        original[u, v] += upper - lower
        balance[u] -= lower
        balance[v] += lower
        edges.append((u, v, lower))

    before = lambda j: ports + 2 * j
    after = lambda j: ports + 2 * j + 1
    for i, (supply, entry) in enumerate(zip(supplies, entries)):
        edge(root, i, upper=supply)
        edge(i, before(entry))
    for j, demand in enumerate(demands):
        edge(before(j), after(j), lower=demand)
        edge(after(j), sink)
        for k in np.flatnonzero(adjacency[j]):
            edge(after(j), before(k))
    edge(sink, root)
    needed = 0.
    for j, amount in enumerate(balance[:sink + 1]):
        if amount > 0:
            residual[source, j] = amount
            needed += amount
        elif amount < 0:
            residual[j, target] = -amount
    tolerance = 128 * np.finfo(float).eps * large
    sent = 0.
    while True:
        previous = np.full(target + 1, -1, dtype=int)
        previous[source] = source
        ready = deque([source])
        while ready and previous[target] < 0:
            u = ready.popleft()
            for v in np.flatnonzero(residual[u] > tolerance):
                if previous[v] < 0:
                    previous[v] = u
                    ready.append(v)
        if previous[target] < 0:
            break
        amount, node = math.inf, target
        while node != source:
            parent = previous[node]
            amount = min(amount, residual[parent, node])
            node = parent
        node = target
        while node != source:
            parent = previous[node]
            residual[parent, node] -= amount
            residual[node, parent] += amount
            node = parent
        sent += amount
    flow = np.zeros_like(residual)
    for u, v, lower in edges:
        flow[u, v] = original[u, v] - residual[u, v] + lower
    visits = np.array([flow[before(j), after(j)] for j in range(nodes)])
    spatial = np.array([[flow[after(j), before(k)] if adjacency[j, k] else 0.
                         for k in range(nodes)] for j in range(nodes)])
    used = flow[root, :ports].copy()
    return needed - sent <= tolerance, visits, spatial, used


def decoding_budget_curve(amplitude, source_bounds, readout_lip, diameter):
    """Exact uniform-source optimum for branch slopes, head norm and range."""
    deficit = np.maximum(0., 1 - readout_lip * np.asarray(source_bounds, dtype=float))
    chi = 0. if np.any(deficit == 0) else 1 / np.sum(1 / deficit)
    radius = min(amplitude, readout_lip * diameter / 2)
    if radius >= amplitude * (1 - chi):
        risk = amplitude ** 2 * chi ** 2 / 3
    else:
        risk = ((amplitude - radius) ** 3 + chi ** 2 * radius ** 3 / (1 - chi) ** 2) / (3 * amplitude)
    return risk, chi, radius


def lipschitz_regression(features, targets, weights, budget):
    """Small exact QP oracle: enumerate active forests, return a dual certificate.

    Identical features are merged with their irreducible target variance.
    The active incidence vectors have rank at most n-1; a forest basis suffices.
    This is a finite correctness oracle, not a large-data solver.
    """
    support, inverse = np.unique(np.asarray(features), axis=0, return_inverse=True)
    targets, weights = np.asarray(targets), np.asarray(weights)
    count = len(support)
    mass = np.bincount(inverse, weights=weights)
    means = np.bincount(inverse, weights=weights * targets) / mass
    noise = np.dot(weights, (targets - means[inverse]) ** 2)
    pairs = [(i, j) for i in range(count) for j in range(count) if i != j]
    if not pairs:
        return means[inverse], noise, 0.
    incidence = np.array([np.eye(count)[i] - np.eye(count)[j] for i, j in pairs])
    distances = np.array([np.linalg.norm(support[i] - support[j]) for i, j in pairs])
    tolerance = 2e-9 * (1 + np.max(abs(means)) + budget * np.max(distances))
    for size in range(count):
        for chosen in itertools.combinations(range(len(pairs)), size):
            roots = list(range(count))
            forest = True
            for edge in chosen:
                i, j = pairs[edge]
                while roots[i] != i:
                    i = roots[i]
                while roots[j] != j:
                    j = roots[j]
                if i == j:
                    forest = False
                    break
                roots[i] = j
            if not forest:
                continue
            if chosen:
                matrix = incidence[list(chosen)]
                gram = (matrix / mass) @ matrix.T
                multipliers = 2 * np.linalg.solve(gram, matrix @ means - budget * distances[list(chosen)])
                divergence = matrix.T @ multipliers
                fitted = means - divergence / (2 * mass)
                if np.min(multipliers) < -tolerance:
                    continue
                penalty = budget * np.dot(multipliers, distances[list(chosen)])
            else:
                fitted = means.copy()
                divergence, penalty = np.zeros(count), 0.
            if np.any(incidence @ fitted - budget * distances > tolerance):
                continue
            dual = np.dot(divergence, means) - np.sum(divergence ** 2 / (4 * mass)) - penalty
            return fitted[inverse], noise, dual
    raise AssertionError("No active-forest optimality certificate found")


def finite_seed_order(shape, source, pairs, prices, coupled):
    """Exact one-edge reverse seed, with all local radii zero."""
    height, width = shape
    row, col = source
    down = row + 1 < height
    if col + 1 < width or (coupled and down):
        return 0
    if not down:
        return ORDER_INF
    intrinsic = 0 if row > 0 else 1 if row + 2 < height or col >= 2 else ORDER_INF
    junction = 0 if any(t >= 2 for t in pairs) else min(prices[:-1], default=ORDER_INF)
    return min(ORDER_INF, intrinsic + junction)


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
        # Lexicographic potentials cover arbitrary offset families. A finite
        # truncation compresses to one linear potential; its infinite union need not.
        for limit in (1, 2, 5, 12, 32):
            steps = [(0, 1)] + [(1, -n) for n in range(1, limit + 1)]
            linear = np.array([1., 1 / (2 * limit)])
            self.assertTrue(all(np.dot(linear, step) > 0 for step in steps))
            self.assertTrue(all(next(v for v in step if v) > 0 for step in steps))
            self.assertTrue(acyclic(steps, 2, 5))
        for first, second in itertools.product((-3., .5, 7.), (.01, 1., 4.)):
            n = max(1, math.floor(first / second) + 1)
            self.assertLess(np.dot([first, second], [1, -n]), 0)
        for dimension in (1, 2, 3):
            steps = [step for step in itertools.product(range(-2, 3), repeat=dimension)
                     if any(step) and next(v for v in step if v) > 0]
            self.assertTrue(acyclic(steps, dimension, 4))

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

    def test_anisotropic_cyclic_frontier(self):
        length = 60
        axis_links = np.abs(np.arange(length + 1)[:, None] - np.arange(length + 1)) <= 1
        cases = 0
        for dimension in (2, 3, 4):
            for radii, initial in itertools.product(itertools.product(range(3), repeat=dimension),
                                                     range(dimension)):
                points = [np.zeros(dimension, dtype=int)]
                for k in range(length):
                    point = points[-1].copy()
                    point[(k + initial) % dimension] += 1
                    points.append(point)
                points = np.asarray(points)
                local_links = np.all(np.abs(points[:, None, :] - points[None, :, :]) <= radii, axis=2)
                minimum = min(radii)
                positions = sorted((axis - initial) % dimension + 1
                                   for axis, radius in enumerate(radii) if radius == minimum)
                reachable = np.arange(length + 1) == 0
                for layers in range(1, 21):
                    reachable = axis_links @ (local_links @ reachable)
                    endpoint = (dimension * minimum * layers + dimension * ((layers - 1) // len(positions))
                                + positions[(layers - 1) % len(positions)])
                    np.testing.assert_array_equal(reachable, np.arange(length + 1) <= endpoint,
                                                  err_msg=str((radii, initial, layers)))
                cases += 1
        self.assertEqual(cases, 423)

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
        # Every within-cell row/column offset and either initial phase parity.
        for stride in range(1, 7):
            for r, c, delta, length in itertools.product(range(stride), range(stride), (0, 1), range(41)):
                steps = np.array([(1, 0) if (i + delta) % 2 == 0 else (0, -1)
                                  for i in range(length)], dtype=int).reshape(-1, 2)
                fine = np.vstack((np.zeros((1, 2), dtype=int), np.cumsum(steps, axis=0)))
                coarse = (fine + (r, c + 50 * stride)) // stride
                changes = np.diff(coarse, axis=0)
                changes = changes[np.any(changes != 0, axis=1)]
                n_a, n_b = (length + 1 - delta) // 2, (length + delta) // 2
                count_a = (r + n_a) // stride
                count_b = (stride - 1 - c + n_b) // stride
                self.assertEqual(len(changes), count_a + count_b)
                if len(changes):
                    first_b = int(2 * (c + 1) - delta < 2 * (stride - r) - 1 + delta)
                    expected = [(1, 0) if (i + first_b) % 2 == 0 else (0, -1)
                                for i in range(len(changes))]
                    np.testing.assert_array_equal(changes, expected)

    def test_full_selective_depth_permeability_frontier(self):
        for delta, length, radius, pairs, beta, coupled in itertools.product(
                (0, 1), range(1, 21), range(3), (1, 2), (0, 1, 2, 5), (False, True)):
            points, mask = oriented_staircase(length, delta, radius + 3)
            value = np.zeros(mask.shape, dtype=np.int64)  # arbitrary nonzero background values
            derivative = np.full_like(value, ORDER_INF)
            derivative[points[0]] = 0
            n_a = (length + 1 - delta) // 2
            for layers in range(1, 5):
                value, derivative = order_block(value, derivative, mask, radius, pairs, beta, coupled)
                deficit = n_a + delta - (radius + 3 * pairs - 1) * layers
                want = min(beta * h + 2 * max(0, deficit - h) for h in range(layers))
                self.assertEqual(derivative[points[-1]], want,
                                 (delta, length, radius, pairs, beta, coupled, layers))

    def test_interleaved_scale_frontier(self):
        length = 160
        sequences = ((1, 2, 4, 2, 1), (2, 4, 8, 4, 2), (1, 4, 8, 1), (4, 1, 2, 8, 2))
        cases, stages_checked = 0, 0
        for scales, delta, offset, mode in itertools.product(sequences, (0, 1), (0, 1, 3),
                                                            ("axis", "uncoupled", "pair", "masked", "mixed")):
            largest = max(scales)
            origin = (offset, ((length // 2 + offset) // largest + 2) * largest - 1 - offset)
            points = [origin]
            for i in range(length):
                row, col = points[-1]
                points.append((row + 1, col) if (i + delta) % 2 == 0 else (row, col - 1))
            shape = (largest * math.ceil((points[-1][0] + 1) / largest),
                     largest * math.ceil((origin[1] + 1) / largest))
            value = np.zeros(shape)
            value[origin] = 1
            previous_scale, k = 1, 0
            for j, stride in enumerate(scales):
                radius, pairs = 1 + j % 2, 1 + j % 2
                kind = ("axis" if j % 2 else "pair") if mode == "mixed" else mode
                if stride > previous_scale:
                    factor = stride // previous_scale
                    height, width = value.shape
                    value = value.reshape(height // factor, factor, width // factor, factor).sum((1, 3))
                elif stride < previous_scale:
                    factor = previous_scale // stride
                    value = value.repeat(factor, axis=0).repeat(factor, axis=1)
                coordinates = np.asarray(points) // stride
                mask = np.zeros(value.shape, dtype=bool)
                mask[tuple(coordinates.T)] = True
                value *= mask
                out = local_mix(value, mask, radius)
                if kind == "axis":
                    out = out + phase(out, mask) + phase(out, mask, (-1, -1))
                else:
                    for _ in range(1 if kind == "masked" else pairs):
                        forward = phase(out, mask, coupled=kind != "uncoupled")
                        reverse = phase(forward * mask if kind == "masked" else forward,
                                        mask, (-1, -1), coupled=kind != "uncoupled")
                        out = out + forward + reverse
                value = (value + out) * mask
                value /= value.max()
                k = min(length, hierarchy_frontier(k, stride, radius, pairs, kind, origin, delta))
                reached = np.flatnonzero(value[tuple(coordinates.T)] > 0)
                np.testing.assert_array_equal(reached, np.arange(k + 1),
                                              err_msg=str((scales, delta, offset, mode, j)))
                previous_scale = stride
                stages_checked += 1
            cases += 1
        self.assertEqual((cases, stages_checked), (120, 570))

    def test_complete_hierarchy_profiles_and_prefix_criterion(self):
        def points_from(origin, delta, length, shape):
            points = [origin]
            for i in range(length):
                row, col = points[-1]
                point = (row + 1, col) if (i + delta) % 2 == 0 else (row, col - 1)
                if not all(0 <= v < size for v, size in zip(point, shape)):
                    return None
                points.append(point)
            return points

        def positive(value, mask, radius, pairs, kind, coupled):
            out = local_mix(value, mask, radius)
            if kind == 'axis':
                out = out + phase(out, mask) + phase(out, mask, (-1, -1))
            else:
                for _ in range(pairs):
                    forward = phase(out, mask, coupled=coupled)
                    reverse = phase(forward * mask if kind == 'masked' else forward,
                                    mask, (-1, -1), coupled)
                    out = out + forward + reverse
            return (value + out) * mask

        modes = (('axis', 1, False), ('masked', 1, False), ('masked', 1, True),
                 ('raw', 1, False), ('raw', 2, False), ('raw', 1, True), ('raw', 2, True))
        matrices = columns = prefix_tests = 0
        for origin, delta, length, radius, mode in itertools.product(
                itertools.product(range(4), repeat=2), (0, 1), range(1, 5), (0, 1), modes):
            shape = (4, 4)
            points = points_from(origin, delta, length, shape)
            if points is None:
                continue
            mask = np.zeros(shape, bool)
            mask[tuple(np.array(points).T)] = True
            kind, pairs, coupled = mode
            profile = block_reach_profile(mask, radius, pairs, kind, coupled)
            q = np.empty((len(points), len(points)), bool)
            for j, point in enumerate(points):
                value = np.zeros(shape)
                value[point] = 1
                actual = positive(value, mask, radius, pairs, kind, coupled) > 0
                bit = 1 << np.ravel_multi_index(point, shape).item()
                expected = np.array([bool(v & bit) for v in profile.flat]).reshape(shape)
                np.testing.assert_array_equal(actual, expected,
                                              err_msg=str((origin, delta, length, radius, mode, j)))
                q[:, j] = expected[tuple(np.array(points).T)]
                columns += 1
            arrivals = np.where(q, np.arange(len(points))[None, :], len(points)).min(axis=1)
            certified = bool(np.all(np.diff(arrivals) >= 0))
            all_prefixes = True
            for end in range(len(points)):
                reached = np.flatnonzero(q[:, :end + 1].any(axis=1))
                is_prefix = np.array_equal(reached, np.arange(reached[-1] + 1))
                all_prefixes = all_prefixes and is_prefix
                self.assertEqual(reached.tolist(), np.flatnonzero(arrivals <= end).tolist())
                if kind == 'axis' or kind == 'masked' or coupled or radius > 0 or delta == 0:
                    self.assertTrue(is_prefix)
                    if kind == 'axis':
                        last = end + 2 * radius + 1
                    else:
                        capacity = radius + 1 if kind == 'masked' else radius + 3 * pairs - 1
                        last = end + 2 * capacity - (end + delta) % 2
                        masked_seed = kind == 'masked' and end == 0 and delta == 1
                        no_neighbour = all(origin[i] + 1 == shape[i] for i in range(2))
                        raw_seed = kind == 'raw' and coupled and end == 0 and delta == 1 and length == 1 and no_neighbour
                        if radius == 0 and (masked_seed or raw_seed):
                            last = 0
                    self.assertEqual(reached[-1], min(length, last))
                prefix_tests += 1
            self.assertEqual(certified, all_prefixes)
            matrices += 1
        self.assertGreater(matrices, 200)
        self.assertEqual(columns, prefix_tests)

        # The old endpoint-only law fails on a finite strict seed and on a gap.
        points = [(0, 1), (0, 0), (1, 0)]
        mask = np.array([[True, True], [True, False]])
        for kind, wanted in (('raw', [0, 2]), ('masked', [0])):
            value = np.zeros((2, 2)); value[points[0]] = 1
            out = positive(value, mask, 0, 1, kind, False)
            self.assertEqual([i for i, p in enumerate(points) if out[p] > 0], wanted)

        sequences = ((1, 2, 1), (2, 1, 2), (1, 2, 4, 2, 1),
                     (4, 2, 1), (2, 4, 1), (1, 4, 1))
        stages = 0
        for scales, origin, delta, mode in itertools.product(
                sequences, ((0, 7), (0, 6), (1, 7), (3, 4)), (0, 1), range(5)):
            shape = (8, 8)
            points = points_from(origin, delta, 6, shape)
            if points is None:
                continue
            value = np.zeros(shape); value[origin] = 1
            reached = value > 0
            previous = 1
            for j, stride in enumerate(scales):
                if stride > previous:
                    factor = stride // previous
                    height, width = value.shape
                    value = value.reshape(height // factor, factor, width // factor, factor).sum((1, 3))
                    reached = reached.reshape(height // factor, factor, width // factor, factor).any((1, 3))
                elif stride < previous:
                    factor = previous // stride
                    value = value.repeat(factor, axis=0).repeat(factor, axis=1)
                    reached = reached.repeat(factor, axis=0).repeat(factor, axis=1)
                mask = np.zeros(value.shape, bool)
                coordinates = np.array(points) // stride
                mask[tuple(coordinates.T)] = True
                kind, pairs, coupled = modes[(mode + j) % len(modes)]
                radius = int((mode + j) % 3 == 2)
                profile = block_reach_profile(mask, radius, pairs, kind, coupled)
                active = sum(1 << int(i) for i in np.flatnonzero(reached))
                reached = np.array([bool(v & active) for v in profile.flat]).reshape(mask.shape)
                value = positive(value * mask, mask, radius, pairs, kind, coupled)
                value /= value.max()
                np.testing.assert_array_equal(reached, value > 0,
                                              err_msg=str((scales, origin, delta, mode, j)))
                previous = stride
                stages += 1
        self.assertGreater(stages, 500)

    def test_aligned_hierarchy_rounded_budget(self):
        for tail, shift in itertools.product(itertools.product((1, 2, 4, 8), repeat=4), range(3)):
            scales = (1,) + tail
            origin, k, physical, rounding, weighted, previous = (0, max(scales) - 1), 0, 1, 0, 0, 1
            coarsening_bound = 0
            for j, stride in enumerate(scales):
                capacity = 3 + (j + shift) % 5
                k = hierarchy_frontier(k, stride, capacity - 2, 1, "pair", origin, 0)
                residue = stride * ((physical + stride - 1) // stride) - physical
                self.assertLessEqual(residue, max(0, stride - previous))
                physical = stride * (capacity + (physical + stride - 1) // stride)
                rounding += residue
                weighted += stride * capacity
                coarsening_bound += max(0, stride - previous)
                self.assertEqual(k, 2 * physical - 2)
                self.assertEqual(k, 2 * (weighted + rounding))
                self.assertLessEqual(rounding, coarsening_bound)
                previous = stride
        for largest in (2, 4, 8, 16, 32):
            multiple = math.ceil(4 / largest)
            for excess, expected in ((-1, 0), (0, largest - 1)):
                physical, residues = 1, 0
                for stride, capacity in ((1, multiple * largest + excess), (largest, 3), (1, 4)):
                    residues += stride * ((physical + stride - 1) // stride) - physical
                    physical = stride * (capacity + (physical + stride - 1) // stride)
                self.assertEqual(residues, expected)

    def test_terminal_allocation_and_finite_policy(self):
        rng = np.random.default_rng(106)
        for dimension, transitions, blocked in ((2, 5, ()), (2, 6, ((2, 0),)),
                                               (3, 4, ()), (3, 5, ((1, 1, 0),))):
            vertices = [node for node in itertools.product(range(transitions + 1), repeat=dimension)
                        if sum(node) <= transitions and node not in blocked]
            vertices.sort(key=sum)
            root = (0,) * dimension

            def neighbours(node):
                return [tuple(x + int(axis == j) for j, x in enumerate(node)) for axis in range(dimension)]

            def forward(policy, retention=1.):
                mass = dict.fromkeys(vertices, 0.)
                mass[root] = 1
                for node in vertices:
                    if sum(node) == transitions:
                        continue
                    for probability, child in zip(policy[node], neighbours(node)):
                        if child in mass:
                            mass[child] += mass[node] * retention * probability
                return mass

            uniform = {node: np.full(dimension, 1 / dimension) for node in vertices}
            baseline = forward(uniform)
            terminals = [node for node in vertices if sum(node) == transitions and baseline[node] > 0]
            demand = rng.uniform(.01, 2, size=len(terminals))
            demand /= demand.sum()
            h = dict.fromkeys(vertices, 0.)
            for node, desired in zip(terminals, demand):
                h[node] = desired / baseline[node]
            ideal = {}
            for node in reversed(vertices):
                if sum(node) < transitions:
                    h[node] = sum(h.get(child, 0.) for child in neighbours(node)) / dimension
                ideal[node] = (np.array([h.get(child, 0.) for child in neighbours(node)]) / (dimension * h[node])
                               if h[node] > 0 and sum(node) < transitions else np.full(dimension, 1 / dimension))
            self.assertAlmostEqual(h[root], 1)
            mass = forward(ideal)
            np.testing.assert_allclose([mass[node] for node in terminals], demand, atol=2e-15)
            path_kl = 0.
            for node in vertices:
                if sum(node) == transitions:
                    continue
                positive = ideal[node] > 0
                path_kl += mass[node] * np.sum(ideal[node][positive] * np.log(dimension * ideal[node][positive]))
            terminal_kl = sum(desired * math.log(desired / baseline[node]) for node, desired in zip(terminals, demand))
            self.assertAlmostEqual(path_kl, terminal_kl)
            for delta in (.01, .2, .7):
                eta = delta / (2 * transitions)
                finite = {node: (1 - eta) * policy + eta / dimension for node, policy in ideal.items()}
                actual = forward(finite, 1 - eta)
                for node, desired in zip(terminals, demand):
                    self.assertGreaterEqual(actual[node] + 1e-15, (1 - delta) * desired)
                for policy in finite.values():
                    self.assertLessEqual(np.ptp(np.log(policy)), math.log(dimension / eta) + 1e-14)

    def test_simultaneous_recovery_allocation(self):
        rng = np.random.default_rng(91)
        for count, variance, gain in itertools.product((1, 2, 7, 21), (.2, 1, 3), (.1, .7, 5)):
            interference = rng.uniform(.01, 4., size=count)
            b = np.sqrt(interference / variance) / gain
            total = b.sum()
            allocation = b / total
            error = 1 / (1 + (allocation / b) ** 2)
            optimum = total ** 2 / (1 + total ** 2)
            np.testing.assert_allclose(error, optimum, rtol=2e-15)
            label_allocation = np.sqrt(interference) / np.sqrt(interference).sum()
            label_optimum = .5 * math.erfc(gain / np.sqrt(interference).sum() / math.sqrt(2))
            label_error = [.5 * math.erfc(gain * mass / sigma / math.sqrt(2))
                           for mass, sigma in zip(label_allocation, np.sqrt(interference))]
            np.testing.assert_allclose(label_error, label_optimum, rtol=3e-14)
            for _ in range(50):
                proposal = rng.dirichlet(np.ones(count))
                measured = np.max(1 / (1 + (proposal / b) ** 2))
                self.assertGreaterEqual(measured + 1e-14, optimum)
                label_measured = max(.5 * math.erfc(gain * mass / sigma / math.sqrt(2))
                                     for mass, sigma in zip(proposal, np.sqrt(interference)))
                self.assertGreaterEqual(label_measured + 1e-14, label_optimum)
                targets = rng.uniform(.005, .995, size=count)
                minimum_mass = b * np.sqrt(1 / targets - 1)
                needed = minimum_mass.sum()
                if needed <= 1:
                    feasible = minimum_mass + (1 - needed) / count
                    recovered = 1 / (1 + (feasible / b) ** 2)
                    self.assertTrue(np.all(recovered <= targets + 1e-14))
                else:
                    shortfall = minimum_mass / needed
                    recovered = 1 / (1 + (shortfall / b) ** 2)
                    self.assertTrue(np.all(recovered > targets))
            for delta in (.01, .2, .7):
                guaranteed = 1 / (1 + ((1 - delta) * allocation / b) ** 2)
                np.testing.assert_allclose(guaranteed, total ** 2 / (total ** 2 + (1 - delta) ** 2))

    def test_fresh_injection_port_optimum(self):
        rng = np.random.default_rng(421)
        for ports, queries, trial in itertools.product((1, 2, 3), (3, 6), range(12)):
            supplies = rng.uniform(.2, 2, size=ports)
            difficulties = rng.uniform(.1, 3, size=queries)
            masks = rng.integers(1, 1 << ports, size=queries)
            if trial % 4 == 0:
                masks[0] = 0
            reaches = [{i for i in range(ports) if bits & (1 << i)} for bits in masks]
            optimum = port_standardized_optimum(supplies, reaches, difficulties)
            naive = math.inf
            for bits in range(1, 1 << queries):
                selected = [j for j in range(queries) if bits & (1 << j)]
                accessible = set().union(*(reaches[j] for j in selected))
                naive = min(naive, sum(supplies[i] for i in accessible) / difficulties[selected].sum())
            self.assertAlmostEqual(optimum, naive)
            for factor in (.9, 1., 1.01):
                level = factor * optimum if optimum else (.01 if factor > 1 else 0.)
                needed = level * difficulties
                flow = terminal_flow(supplies, reaches, needed)
                self.assertTrue(np.all(flow.sum(axis=1) <= supplies + 1e-12))
                if factor <= 1:
                    np.testing.assert_allclose(flow.sum(axis=0), needed, atol=1e-12)
                else:
                    self.assertGreater(np.sum(needed) - flow.sum(), 1e-8)

        # The first injection is fixed, then all later columns use the existing
        # rank-one routing. Build the attaining policy with the five sweep algebra.
        for dimension, steps, blocked in ((2, 4, ()), (2, 5, ((2, 0),)),
                                          (3, 4, ()), (3, 5, ((1, 1, 0),))):
            vertices = [x for x in itertools.product(range(steps + 1), repeat=dimension)
                        if 1 <= sum(x) <= steps and x not in blocked]
            vertices.sort(key=sum)
            ports = [tuple(int(j == i) for j in range(dimension)) for i in range(dimension)]
            terminals = [x for x in vertices if sum(x) == steps]
            supplies = np.ones(dimension)
            alpha = .7 / dimension  # a finite, strictly contracting baseline

            def children(x):
                return [tuple(v + int(j == i) for j, v in enumerate(x)) for i in range(dimension)]

            def forward(policy, initial, retention=1.):
                mass = {x: np.array(initial.get(x, 0.), dtype=float) for x in vertices}
                for x in vertices:
                    if sum(x) < steps:
                        for probability, y in zip(policy[x], children(x)):
                            if y in mass:
                                mass[y] = mass[y] + mass[x] * probability * retention
                return mass

            baseline = {x: np.full(dimension, alpha) for x in vertices}
            z = [forward(baseline, {port: 1.}) for port in ports]
            z0 = {x: sum(field[x] for field in z) for x in vertices}
            terminals = [x for x in terminals if z0[x] > 0]
            reaches = [{i for i, field in enumerate(z) if field[x] > 0} for x in terminals]
            difficulties = np.ones(len(terminals))
            difficulties[0] = 20.  # a proper subset of initial ports becomes the bottleneck
            optimum = port_standardized_optimum(supplies, reaches, difficulties)
            self.assertLess(optimum, supplies.sum() / difficulties.sum())
            groups = sorted(set(frozenset(reached) for reached in reaches), key=lambda t: (len(t), tuple(t)))
            group_demands = np.array([sum(b for reached, b in zip(reaches, difficulties) if reached == group)
                                      for group in groups])

            def reverse(injections):
                result = {x: np.array(injections.get(x, 0.), dtype=float) for x in vertices}
                for x in reversed(vertices):
                    if sum(x) < steps:
                        result[x] = result[x] + alpha * sum(result.get(y, 0.) for y in children(x))
                return result

            for group, demand in zip(groups, group_demands):
                field = reverse({x: b / z0[x] for x, reached, b in zip(terminals, reaches, difficulties)
                                 if reached == group})
                self.assertAlmostEqual(sum(field[port] for port in ports), demand)
            group_flow = terminal_flow(supplies, groups, optimum * group_demands)
            for constant in group_flow.flat:
                broadcast = forward(baseline, dict.fromkeys(ports, constant))
                for x in vertices:
                    if z0[x] > 0:
                        self.assertAlmostEqual(broadcast[x] / z0[x], constant)
            h = []
            for i in range(dimension):
                injections = {}
                for x, reached, b in zip(terminals, reaches, difficulties):
                    if i in reached:
                        group = groups.index(frozenset(reached))
                        injections[x] = group_flow[i, group] * b / (group_demands[group] * z[i][x])
                h.append(reverse(injections))
            ideal = {}
            for x in vertices:
                denominator = sum(z[i][x] * h[i][x] for i in range(dimension))
                if sum(x) < steps and denominator > 0:
                    ideal[x] = np.array([alpha * sum(z[i][x] * h[i].get(y, 0.) for i in range(dimension)) / denominator
                                         for y in children(x)])
                    self.assertAlmostEqual(ideal[x].sum(), 1)
                else:
                    ideal[x] = np.full(dimension, 1 / dimension)
            actual = forward(ideal, dict(zip(ports, supplies)))
            standardized = np.array([actual[x] for x in terminals]) / difficulties
            self.assertAlmostEqual(standardized.min(), optimum)
            for delta in (.01, .2):
                eta = delta / (2 * steps)
                finite = {x: (1 - eta) * policy + eta / dimension for x, policy in ideal.items()}
                actual = forward(finite, dict(zip(ports, supplies)), 1 - eta)
                standardized = np.array([actual[x] for x in terminals]) / difficulties
                self.assertGreaterEqual(standardized.min() + 1e-14, (1 - delta) * optimum)

    def test_dense_query_antichain_optimum(self):
        rng = np.random.default_rng(613)
        for nodes, ports, trial in itertools.product(range(3, 8), (1, 2, 3), range(8)):
            adjacency = np.triu(rng.random((nodes, nodes)) < .35, 1)
            reach = np.eye(nodes, dtype=bool)
            for j in reversed(range(nodes)):
                for k in np.flatnonzero(adjacency[j]):
                    reach[j] |= reach[k]
            entries = list(range(ports))
            accessible = [{i for i, entry in enumerate(entries) if reach[entry, j]} for j in range(nodes)]
            supplies = rng.uniform(.1, 2, ports)
            difficulties = rng.uniform(.1, 3, nodes)
            antichains = []
            for bits in range(1, 1 << nodes):
                selected = [j for j in range(nodes) if bits & (1 << j)]
                if any(reach[j, k] or reach[k, j] for j, k in itertools.combinations(selected, 2)):
                    continue
                covered = set().union(*(accessible[j] for j in selected))
                antichains.append((selected, covered, difficulties[selected].sum()))
            optimum = min(sum(supplies[i] for i in covered) / weight
                          for _, covered, weight in antichains)
            subset_optimum = math.inf
            for bits in range(1 << ports):
                subset = {i for i in range(ports) if bits & (1 << i)}
                width = max((weight for _, covered, weight in antichains if covered <= subset), default=0.)
                if width > 0:
                    subset_optimum = min(subset_optimum, sum(supplies[i] for i in subset) / width)
            self.assertAlmostEqual(optimum, subset_optimum)
            for factor in (.95, 1., 1.01):
                level = factor * optimum if optimum else (.001 if factor > 1 else 0.)
                needed = level * difficulties
                feasible, visits, spatial, used = visit_flow(supplies, entries, adjacency, needed)
                self.assertEqual(feasible, factor <= 1, (nodes, ports, trial, factor))
                if not feasible:
                    continue
                np.testing.assert_allclose(visits, np.bincount(entries, weights=used, minlength=nodes)
                                           + spatial.sum(axis=0), atol=1e-12)
                self.assertTrue(np.all(visits >= needed - 1e-12))
                self.assertTrue(np.all(spatial.sum(axis=1) <= visits + 1e-12))
                policy = np.divide(spatial, visits[:, None], out=np.zeros_like(spatial),
                                   where=visits[:, None] > 0)
                actual = np.bincount(entries, weights=supplies, minlength=nodes).astype(float)
                for j in range(nodes):
                    actual += actual[j] * policy[j]
                self.assertTrue(np.all(actual >= needed - 1e-12))
                if factor == 1:
                    self.assertAlmostEqual(np.min(actual / difficulties), optimum)
            # When every query is terminal, the former bipartite formula is recovered.
            terminal_reaches = [accessible[j] for j in range(nodes) if not adjacency[j].any()]
            terminal_weights = [difficulties[j] for j in range(nodes) if not adjacency[j].any()]
            self.assertGreaterEqual(port_standardized_optimum(supplies, terminal_reaches, terminal_weights)
                                    + 1e-12, optimum)

        # On a tree the weighted width and attaining policy need one reverse
        # coefficient sweep and one forward value sweep, including internal queries.
        for nodes, trial in itertools.product(range(3, 11), range(8)):
            adjacency = np.zeros((nodes, nodes), dtype=bool)
            for j in range(1, nodes):
                adjacency[rng.integers(j), j] = True
            difficulties = rng.uniform(.1, 4, nodes)
            width = difficulties.copy()
            for j in reversed(range(nodes)):
                width[j] = max(difficulties[j], width[adjacency[j]].sum())
            policy = adjacency * width[None, :] / width[:, None]
            actual = np.zeros(nodes)
            actual[0] = 1.7
            for j in range(nodes):
                actual += actual[j] * policy[j]
            np.testing.assert_allclose(actual, 1.7 * width / width[0])
            self.assertAlmostEqual(np.min(actual / difficulties), 1.7 / width[0])
            dimension = max(2, int(adjacency.sum(axis=1).max()))
            for delta in (.01, .2):
                eta = delta / nodes
                finite = (1 - eta) * policy + eta * adjacency / (dimension + 1)
                carried = np.zeros(nodes)
                carried[0] = 1.7
                for j in range(nodes):
                    carried += carried[j] * finite[j]
                self.assertTrue(np.all(carried >= (1 - delta) * actual - 1e-12))
                retention = (1 - eta) * policy.sum(axis=1) + eta * dimension / (dimension + 1)
                self.assertTrue(np.all(np.abs(np.log(retention / (1 - retention)))
                                       <= math.log((dimension + 1) / eta) + 1e-12))

    def test_heterogeneous_and_boundary_frontiers(self):
        configurations = (
            ((0, 1, 2), (1, 2, 1), (0, 3, 1)),
            ((2, 0, 1), (2, 1, 2), (5, 1, 0)),
            ((0, 0, 0), (1, 1, 1), (1, 0, 2)),
            ((1, 1, 2), (1, 2, 1), (0, 1, 5)),
            ((0, 1, 0), (1, 1, 2), (.25, math.sqrt(2), .75)),
            ((1, 0, 1), (1, 2, 1), (math.pi, .5, math.sqrt(3))),
        )
        for delta, length, config, coupled in itertools.product((0, 1), range(1, 33),
                                                               configurations, (False, True)):
            radii, pairs, prices = config
            points, mask = oriented_staircase(length, delta, max(radii) + 3)
            value = np.zeros(mask.shape, dtype=np.int64)
            derivative = np.full_like(value, ORDER_INF)
            derivative[points[0]] = 0
            capacity = 0
            for j, (radius, count, beta) in enumerate(zip(radii, pairs, prices)):
                capacity += radius + 3 * count - 1
                value, derivative = order_block(value, derivative, mask, radius, count, beta, coupled)
                deficit = max(0, (length + 1 - delta) // 2 + delta - capacity)
                saving = sum(max(0, 2 - price) for price in sorted(prices[:j])[:deficit])
                self.assertAlmostEqual(derivative[points[-1]], 2 * deficit - saving, places=10,
                                       msg=str((delta, length, config, coupled, j)))
        # Clip all image margins: the source is at a corner of the endpoint rectangle.
        for delta, length, radius, beta in itertools.product((0, 1), range(1, 25), (1, 2), (0, 1, 2, 5)):
            points, mask = oriented_staircase(length, delta, 0)
            value = np.zeros(mask.shape, dtype=np.int64)
            derivative = np.full_like(value, ORDER_INF)
            derivative[points[0]] = 0
            for layers in range(1, 4):
                value, derivative = order_block(value, derivative, mask, radius, 1, beta, False)
                deficit = (length + 1 - delta) // 2 + delta - (radius + 2) * layers
                want = min(beta * h + 2 * max(0, deficit - h) for h in range(layers))
                self.assertEqual(derivative[points[-1]], want)

    def test_full_nonlinear_derivative_order(self):
        # Complex differentiation of the actual nonlinear recurrence is independent
        # of the order algebra; B/C and both phases depend on the original input.
        step = 1e-25
        for delta, radius, layers, beta, coupled in itertools.product((0, 1), (0, 1), (1, 2),
                                                                     (0, .25, 1, math.sqrt(2), 2, math.pi),
                                                                     (False, True)):
            length = 10
            points, mask = oriented_staircase(length, delta, radius + 3)

            def run(epsilon):
                v = np.ones(mask.shape, dtype=complex)
                v[points[0]] += step * 1j
                for _ in range(layers):
                    gate = np.where(mask, 1., epsilon) * (.8 + .1 * np.tanh(v))
                    u = local_mix(v, np.ones(mask.shape), radius) * (1 + .1 * np.tanh(v))
                    forward = phase(u, gate, coupled=coupled)
                    reverse = phase(forward, gate, (-1, -1), coupled)
                    out = (u + forward + reverse) * (1 + .15 * np.tanh(v))
                    v = v + np.where(mask, 1., epsilon ** beta) * out
                return v[points[-1]].imag / step

            # Real prices can have sub-unit exponent gaps. Use a scale where
            # their corrections vanish, while the leading tangent stays normal.
            epsilon = 1e-24 if beta not in (0, 1, 2) else 1e-7
            small, large = run(epsilon), run(3 * epsilon)
            measured = math.log(large / small) / math.log(3)
            deficit = (length + 1 - delta) // 2 + delta - (radius + 2) * layers
            want = min(beta * h + 2 * max(0, deficit - h) for h in range(layers))
            self.assertAlmostEqual(measured, want, delta=2e-5)

    def test_task_innovation_frontier_and_normalized_attainment(self):
        inputs = np.array(list(itertools.product((-1., 1.), repeat=3)))
        weights = np.array([1., 2., 3., 4., 2., 1., 5., 3.])
        weights /= weights.sum()  # correlated payloads are allowed
        target = inputs[:, 0] * inputs[:, 1] + 2 * inputs[:, 2] + inputs[:, 1]
        means, risks = [], []
        for reached in ((), (0,), (0, 1), (0, 1, 2)):
            prediction = np.empty(len(inputs))
            groups = {}
            for i, sample in enumerate(inputs):
                groups.setdefault(tuple(sample[list(reached)]), []).append(i)
            for indices in groups.values():
                prediction[indices] = np.average(target[indices], weights=weights[indices])
            means.append(prediction)
            risks.append(np.sum(weights * (target - prediction) ** 2))
        self.assertGreater(risks[0], risks[1])
        self.assertAlmostEqual(risks[-1], 0)
        for j in range(len(risks) - 1):
            self.assertAlmostEqual(risks[j] - risks[j + 1],
                                   np.sum(weights * (means[j + 1] - means[j]) ** 2))
        kernel = np.array([[1., 0., 0.], [.2, 1., 0.], [0., .4, 1.]])
        payload = np.array([-.7, 1.3, .21])
        for centered in (False, True):
            features = np.zeros((3, 7))
            for p in range(3):
                features[p, 2 * p:2 * p + 2] = payload[p], 1.
            for depth in range(1, 4):
                features = kernel @ features
                if centered:
                    features -= features.mean(axis=1, keepdims=True)
                features = 1.7 * features / np.sqrt((features ** 2).mean(axis=1, keepdims=True) + .01)
                if centered:
                    features += np.array([[.2], [-.4], [.7]])
                for q, p in itertools.product(range(3), repeat=2):
                    pair = features[q, 2 * p:2 * p + 2] - features[q, -1]
                    if np.linalg.matrix_power(kernel, depth)[q, p] > 0:
                        self.assertAlmostEqual(pair[0] / pair[1], payload[p], places=12)
                    else:
                        np.testing.assert_allclose(pair, 0, atol=2e-14)

        # Query identity can be retained in existing residual lanes rather
        # than supplied freely to the final head. Its reference is separate.
        for centered in (False, True):
            features = np.zeros((3, 10))
            for p in range(3):
                features[p, 2 * p:2 * p + 2] = payload[p], 1.
                features[p, 7:] = p + 1, 1., 0.
            for depth in range(1, 4):
                features[:, :7] = kernel @ features[:, :7]
                if centered:
                    features -= features.mean(axis=1, keepdims=True)
                features = 1.7 * features / np.sqrt((features ** 2).mean(axis=1, keepdims=True) + .01)
                if centered:
                    features += np.array([[.2], [-.4], [.7]])
                for q in range(3):
                    label = (features[q, 7] - features[q, 9]) / (features[q, 8] - features[q, 9])
                    self.assertAlmostEqual(label, q + 1)
                    for p in range(3):
                        pair = features[q, 2 * p:2 * p + 2] - features[q, 6]
                        if np.linalg.matrix_power(kernel, depth)[q, p] > 0:
                            self.assertAlmostEqual(pair[0] / pair[1], payload[p], places=12)
                        else:
                            np.testing.assert_allclose(pair, 0, atol=2e-14)

    def test_controlled_information_identity(self):
        # Freeze the controller in the program on the original product domain.
        # The observable transcript records both the selected sites and values.
        inputs = list(itertools.product((-1., 1.), repeat=3))
        weights = np.arange(1., len(inputs) + 1)
        weights /= weights.sum()
        atoms, probabilities, targets, features, transcripts, full = [], [], [], [], [], []
        for x, weight in zip(inputs, weights):
            configuration = int(x[0] != x[2])
            selected = (configuration, True, False)
            transcript = (configuration, selected, tuple(v if keep else 0. for v, keep in zip(x, selected)))
            feature = x[1] + configuration * x[0]
            for noise in (-.3, .3):
                atoms.append(x)
                probabilities.append(weight / 2)
                targets.append(2 * x[0] - x[1] + 3 * x[0] * x[2] + noise)
                features.append(feature)
                transcripts.append(transcript)
                full.append(x)
        probability, y, f = map(np.asarray, (probabilities, targets, features))

        def project(keys):
            result = np.empty(len(y))
            for key in set(keys):
                selected = np.array([item == key for item in keys])
                result[selected] = np.dot(probability[selected], y[selected]) / probability[selected].sum()
            return result

        mt, mf, mx = project(transcripts), project(features), project(full)
        prediction = .7 * f + .2
        supplied = np.dot(probability, (y - mt) ** 2)
        compressed = np.dot(probability, (mt - mf) ** 2)
        decoded = np.dot(probability, (mf - prediction) ** 2)
        self.assertAlmostEqual(np.dot(probability, (y - prediction) ** 2), supplied + compressed + decoded)
        self.assertGreater(supplied, np.dot(probability, (y - mx) ** 2))
        self.assertGreater(compressed, 0)
        self.assertGreater(decoded, 0)
        # Nested transcript increments are exact, without assuming that a
        # compressed residual sum retains the preceding feature vector.
        coarse_keys = [(x[1],) for x in atoms]
        intermediate = [(x[1], int(x[0] != x[2])) for x in atoms]
        m0, m1 = project(coarse_keys), project(intermediate)
        for before, after in ((m0, m1), (m1, mt), (mt, mx)):
            self.assertAlmostEqual(np.dot(probability, (y - before) ** 2)
                                   - np.dot(probability, (y - after) ** 2),
                                   np.dot(probability, (after - before) ** 2))

    def test_joint_background_carrier_attainment(self):
        # One carrier algorithm and one canonical read-out are used for every
        # gate mask, latent background, payload and query. C is never an input
        # to the final head. The latent bit deliberately affects the label.
        inputs = np.array(list(itertools.product((-1., 0., 1.), repeat=4)))
        observed = 0
        for normalization in ('rms', 'layer'):
            records, contexts, labels, weights, sources, arrived_sources = [], [], [], [], [], []
            for context in itertools.product((0, 1), repeat=3):
                transition = np.zeros((4, 4))
                transition[1, 0], transition[2, 1], transition[3, 2] = .4 * context[0], .6 * context[1], .8
                kernel = np.eye(4) + transition + transition @ transition + np.linalg.matrix_power(transition, 3)
                features = np.zeros((len(inputs), 4, 12))
                for p in range(4):
                    features[:, p, 2 * p] = inputs[:, p]
                    features[:, p, 2 * p + 1] = 1
                    features[:, p, 9:12] = [p, 1, 0]
                for stage in range(3):
                    features[:, :, :9] = np.einsum('qp,apc->aqc', kernel, features[:, :, :9])
                    centered = features if normalization == 'rms' else features - features.mean(axis=2, keepdims=True)
                    features = centered / np.sqrt((centered ** 2).mean(axis=2, keepdims=True) + 1e-5)
                    features = (1 + .04 * stage) * features + .13 * (stage - 1)
                for row, x in enumerate(inputs):
                    for query in range(4):
                        raw = features[row, query]
                        q_recovered = (raw[9] - raw[11]) / (raw[10] - raw[11])
                        self.assertAlmostEqual(q_recovered, query)
                        expected = kernel[query] > 0
                        record = []
                        for p in range(4):
                            indicator = raw[2 * p + 1] - raw[8]
                            self.assertEqual(indicator > 1e-12, expected[p])
                            value = (raw[2 * p] - raw[8]) / indicator if expected[p] else 0.
                            self.assertAlmostEqual(value, x[p] if expected[p] else 0.)
                            record.append((int(expected[p]), int(round(value))))
                        record = (int(round(q_recovered)), tuple(record))
                        probability = .5 + .25 * (2 * context[2] - 1) + .1 * x[0]
                        for label in (0, 1):
                            records.append(record)
                            contexts.append(context)
                            labels.append(label)
                            weights.append(probability if label else 1 - probability)
                            sources.append(x[0])
                            arrived_sources.append(expected[0])
                        observed += 1
            labels, weights = np.array(labels), np.array(weights)
            weights /= weights.sum()
            posterior = finite_posterior(records, labels, weights, 2)
            conditional = finite_posterior(list(zip(contexts, records)), labels, weights, 2)
            mean, mean_conditional = posterior[:, 1], conditional[:, 1]
            risk = np.dot(weights, (labels - mean) ** 2)
            floor = np.dot(weights, (labels - mean_conditional) ** 2)
            gap = np.dot(weights, (mean - mean_conditional) ** 2)
            self.assertAlmostEqual(risk, floor + gap)
            self.assertAlmostEqual(gap, .25 ** 2)
            log_risk = sum(w * entropy(p) for w, p in zip(weights, posterior))
            log_floor = sum(w * entropy(p) for w, p in zip(weights, conditional))
            information = sum(w * posterior_kl(p, q) for w, p, q in zip(weights, conditional, posterior))
            self.assertAlmostEqual(log_risk, log_floor + information)
            self.assertGreater(information, 0.)
            # For independent source copying, the same record attains the
            # conditional reach floor across all backgrounds simultaneously.
            source = np.array(sources)
            copied = np.array([record[1][0][1] for record in records])
            source_risk = np.dot(weights, (source - copied) ** 2)
            self.assertAlmostEqual(source_risk, (2 / 3) * np.dot(weights, ~np.array(arrived_sources)))
        self.assertEqual(observed, 5184)

    def test_actual_observation_decision_risk(self):
        rng = np.random.default_rng(1210)
        for classes, trial in itertools.product((2, 3), range(6)):
            raw = list(itertools.product((-1., 1.), repeat=4))
            mass = rng.uniform(.1, 2., len(raw))
            mass /= mass.sum()
            labels, weights, contexts, transcript, alternate = [], [], [], [], []
            views = [[] for _ in range(4)]
            for (c, u, v, w), weight in zip(raw, mass):
                z = int(u != v)
                t = (z, u if z else 0., v)
                g, f = (c, t), v + z * u
                scores = np.array([.8 * c + .2 * u - .3 * w, -.5 * c + .4 * v + .1 * w,
                                   .2 * u - .6 * v + .5 * w])[:classes]
                scores += rng.normal(0., .2, classes)
                posterior = np.exp(scores - scores.max())
                posterior /= posterior.sum()
                for label, probability in enumerate(posterior):
                    labels.append(label)
                    weights.append(weight * probability)
                    contexts.append(c)
                    transcript.append(g)
                    alternate.append((c, w))
                    for values, key in zip(views, ((), (f,), (c, f), g)):
                        values.append(key)
            weights, labels = np.array(weights), np.array(labels)
            embedding = np.array([[-2., 1.], [.3, -1.], [2.1, .7]])[:classes]
            targets = embedding[labels]
            pt = finite_posterior(transcript, labels, weights, classes)
            mt = pt @ embedding
            squared_floor = np.dot(weights, ((targets - mt) ** 2).sum(1))
            entropy_floor = sum(w * entropy(p) for w, p in zip(weights, pt))
            error_floor = 1 - np.dot(weights, pt.max(1))
            posteriors, squared_risks, log_risks = [], [], []
            for keys in views:
                pf = finite_posterior(keys, labels, weights, classes)
                posteriors.append(pf)
                mf = pf @ embedding
                q = .6 * np.roll(pf, 1, axis=1) + .4 / classes
                prediction = q @ embedding + [.13, -.21]
                squared_risk = np.dot(weights, ((targets - prediction) ** 2).sum(1))
                compressed = np.dot(weights, ((mt - mf) ** 2).sum(1))
                decoded = np.dot(weights, ((mf - prediction) ** 2).sum(1))
                self.assertAlmostEqual(squared_risk, squared_floor + compressed + decoded)
                squared_risks.append(np.dot(weights, ((targets - mf) ** 2).sum(1)))
                log_risk = -np.dot(weights, np.log(q[np.arange(len(labels)), labels]))
                information = sum(w * posterior_kl(p, f) for w, p, f in zip(weights, pt, pf))
                head_regret = sum(w * posterior_kl(p, f) for w, p, f in zip(weights, pf, q))
                self.assertAlmostEqual(log_risk, entropy_floor + information + head_regret)
                log_risks.append(sum(w * entropy(p) for w, p in zip(weights, pf)))
                chosen = q.argmax(1)
                feature_error = 1 - np.dot(weights, pf.max(1))
                error = np.dot(weights, chosen != labels)
                classification_regret = np.dot(weights, pf.max(1) - pf[np.arange(len(labels)), chosen])
                self.assertAlmostEqual(error, error_floor + (feature_error - error_floor) + classification_regret)
                self.assertGreaterEqual(feature_error - error_floor, -1e-12)
                if abs(feature_error - error_floor) < 1e-12:
                    np.testing.assert_allclose(pt[np.arange(len(labels)), pf.argmax(1)], pt.max(1), atol=1e-12)
                # Conditioning in the proof does not supply C to the real head.
                pcf = finite_posterior(list(zip(contexts, keys)), labels, weights, classes)
                mcf = pcf @ embedding
                oracle_risk = np.dot(weights, ((targets - mcf) ** 2).sum(1))
                hidden = np.dot(weights, ((mcf - mf) ** 2).sum(1))
                self.assertAlmostEqual(squared_risks[-1] - oracle_risk, hidden)
                context_value = sum(w * posterior_kl(p, f) for w, p, f in zip(weights, pcf, pf))
                self.assertAlmostEqual(log_risks[-1] - sum(w * entropy(p) for w, p in zip(weights, pcf)),
                                       context_value)
            for j in range(3):
                before, after = posteriors[j:j + 2]
                self.assertAlmostEqual(squared_risks[j] - squared_risks[j + 1],
                                       np.dot(weights, (((after - before) @ embedding) ** 2).sum(1)))
                self.assertAlmostEqual(log_risks[j] - log_risks[j + 1],
                                       sum(w * posterior_kl(p, q) for w, p, q in zip(weights, after, before)))
            # Different trained encoders need not form a nested pair. A joint
            # analysis view compares both directions without changing either head.
            for keys in (views[1], views[2]):
                p0 = finite_posterior(keys, labels, weights, classes)
                p1 = finite_posterior(alternate, labels, weights, classes)
                pw = finite_posterior(list(zip(keys, alternate)), labels, weights, classes)
                m0, m1, mw = p0 @ embedding, p1 @ embedding, pw @ embedding
                risk_difference = np.dot(weights, ((targets - m0) ** 2).sum(1) - ((targets - m1) ** 2).sum(1))
                self.assertAlmostEqual(risk_difference,
                                       np.dot(weights, ((mw - m0) ** 2).sum(1) - ((mw - m1) ** 2).sum(1)))
                log_difference = sum(w * (entropy(a) - entropy(b)) for w, a, b in zip(weights, p0, p1))
                information_difference = sum(w * (posterior_kl(p, a) - posterior_kl(p, b))
                                             for w, p, a, b in zip(weights, pw, p0, p1))
                self.assertAlmostEqual(log_difference, information_difference)
        # Unobserved context can decide the target even when every transported
        # payload is known: direct checks of Y=C and Y=C*U.
        for product in (False, True):
            c, u = np.array(list(itertools.product((-1, 1), repeat=2))).T
            labels = ((c * u if product else c) > 0).astype(int)
            weights = np.full(4, .25)
            pf = finite_posterior([(int(x),) for x in u], labels, weights, 2)
            pt = finite_posterior(list(zip(c, u)), labels, weights, 2)
            np.testing.assert_allclose(pf, .5)
            self.assertAlmostEqual(sum(w * posterior_kl(p, f) for w, p, f in zip(weights, pt, pf)), math.log(2))

    def test_binary_information_accuracy_region(self):
        def metrics(weights, posterior, keys):
            weights, posterior = np.array(weights), np.array(posterior)
            keep = weights > 0
            weights, posterior = weights[keep], posterior[keep]
            keys = [key for key, selected in zip(keys, keep) if selected]
            coarse = np.zeros(len(weights))
            for key in set(keys):
                selected = np.array([x == key for x in keys])
                coarse[selected] = np.dot(weights[selected], posterior[selected]) / weights[selected].sum()
            r = np.dot(weights, np.minimum(coarse, 1 - coarse))
            s = np.dot(weights, np.minimum(posterior, 1 - posterior))
            information = sum(w * posterior_kl([p, 1 - p], [q, 1 - q])
                              for w, p, q in zip(weights, posterior, coarse))
            return r, s, information

        def bounds(r, s):
            low = 0. if r <= 1e-15 else 2 * r * (math.log(2) - entropy([s / (2 * r), 1 - s / (2 * r)]))
            return low, entropy([r, 1 - r]) - 2 * s * math.log(2)

        for r, fraction in itertools.product((0., .01, .05, .1, .2, .35, .5), (0., .25, .5, .75, 1.)):
            s = r * fraction
            e = s / (2 * r) if r else .5
            lower = ([r, r, 1 - 2 * r], [e, 1 - e, 0.], [0, 0, 1])
            upper = ([1 - r - s, 2 * s, r - s], [0., .5, 1.], [0, 0, 0])
            low, high = bounds(r, s)
            for law, exact in ((lower, low), (upper, high)):
                measured = metrics(*law)
                np.testing.assert_allclose(measured, [r, s, exact], atol=2e-15)
                # A public complement flag enforces balanced label prior while
                # retaining the same error/information values.
                mass, posterior, keys = law
                sym_mass = [w / 2 for _ in (0, 1) for w in mass]
                sym_posterior = [p if not flip else 1 - p for flip in (0, 1) for p in posterior]
                sym_keys = [(flip, key) for flip in (0, 1) for key in keys]
                self.assertAlmostEqual(np.dot(sym_mass, sym_posterior), .5)
                np.testing.assert_allclose(metrics(sym_mass, sym_posterior, sym_keys), measured, atol=2e-15)
            mixture = .37
            mixed_mass = [mixture * w for w in lower[0]] + [(1 - mixture) * w for w in upper[0]]
            mixed_keys = [(0, key) for key in lower[2]] + [(1, key) for key in upper[2]]
            np.testing.assert_allclose(metrics(mixed_mass, lower[1] + upper[1], mixed_keys),
                                       [r, s, mixture * low + (1 - mixture) * high], atol=2e-15)
        # Independent joint laws test the whole region beyond its witnesses.
        rng = np.random.default_rng(1211)
        for trial in range(300):
            weights = rng.uniform(.01, 1., 8)
            weights /= weights.sum()
            posterior = rng.uniform(0, 1, 8)
            if trial % 2 == 0:
                posterior[:3] = 0., .5, 1.
            keys = list(rng.integers(0, 3, 8))
            r, s, information = metrics(weights, posterior, keys)
            low, high = bounds(r, s)
            self.assertLessEqual(s, r + 1e-14)
            self.assertGreaterEqual(information, low - 1e-14)
            self.assertLessEqual(information, high + 1e-14)
        _, _, flat_gain = metrics([.6, .4], [0., .5], [0, 0])
        self.assertAlmostEqual(flat_gain, math.log(1.25))

    def test_conditional_task_quantizer(self):
        # Enumerate all encoders of the observation, not of the unobserved label.
        # Compare with independent ordered partitions of its posterior means.
        context_weights = (.4, .6)
        distributions = ((.1, .2, .3, .4), (.35, .15, .4, .1))
        posterior_means = ((-2., -.5, .3, 2.1), (8., 9.7, 10.4, 12.))
        noise = .3
        for codes in (1, 2, 3):
            direct, posterior = 0., 0.
            for context_mass, probabilities, means in zip(context_weights, distributions, posterior_means):
                probabilities, means = np.array(probabilities), np.array(means)
                best = math.inf
                for assignment in itertools.product(range(codes), repeat=4):
                    loss = 0.
                    for code in range(codes):
                        selected = np.array(assignment) == code
                        if not selected.any():
                            continue
                        center = np.dot(probabilities[selected], means[selected]) / probabilities[selected].sum()
                        # Exact expectation over the two possible noisy labels.
                        loss += .5 * sum(np.dot(probabilities[selected], (means[selected] + n - center) ** 2)
                                         for n in (-noise, noise))
                    best = min(best, loss)
                ordered = math.inf
                for used in range(1, codes + 1):
                    for cuts in itertools.combinations(range(1, 4), used - 1):
                        loss = 0.
                        bounds = (0,) + cuts + (4,)
                        for left, right in zip(bounds, bounds[1:]):
                            mass, values = probabilities[left:right], means[left:right]
                            center = np.dot(mass, values) / mass.sum()
                            loss += np.dot(mass, (values - center) ** 2)
                        ordered = min(ordered, loss)
                direct += context_mass * best
                posterior += context_mass * ordered
            self.assertAlmostEqual(direct, noise ** 2 + posterior)

    def test_posterior_log_loss_quantizer(self):
        distributions = ((.1, .2, .3, .4), (.35, .15, .4, .1))
        binary = (np.array([[.98, .02], [.7, .3], [.35, .65], [.02, .98]]),
                  np.array([[.9, .1], [.4, .6], [.1, .9], [.01, .99]]))
        multiclass = (np.array([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8], [.35, .25, .4]]),
                      np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [.1, .3, .6]]))
        for posteriors in (binary, multiclass):
            for probabilities, posterior in zip(distributions, posteriors):
                probabilities = np.array(probabilities)
                classes = posterior.shape[1]
                irreducible = sum(w * entropy(p) for w, p in zip(probabilities, posterior))
                # All possible posterior centroids, followed by an independent
                # nearest-center search rather than a partition assignment.
                candidates = []
                for bits in range(1, 16):
                    selected = np.array([bool(bits & (1 << i)) for i in range(4)])
                    candidates.append(np.average(posterior[selected], axis=0, weights=probabilities[selected]))
                distortion = np.array([[posterior_kl(p, q) for q in candidates] for p in posterior])
                for codes in (1, 2, 3, 4):
                    direct, best_assignment, best_centers = math.inf, None, None
                    for assignment in itertools.product(range(codes), repeat=4):
                        loss, centers = 0., np.full((codes, classes), 1 / classes)
                        for code in range(codes):
                            selected = np.array(assignment) == code
                            if not selected.any():
                                continue
                            centers[code] = np.average(posterior[selected], axis=0, weights=probabilities[selected])
                            # Expected loss of the noisy labels, not of a label
                            # made available to the encoder.
                            for i in np.flatnonzero(selected):
                                positive = posterior[i] > 0
                                loss -= probabilities[i] * np.dot(posterior[i, positive],
                                                                 np.log(centers[code, positive]))
                        if loss < direct:
                            direct, best_assignment, best_centers = loss, assignment, centers.copy()
                    quantized = math.inf
                    for centers in itertools.combinations(range(len(candidates)), codes):
                        nearest = distortion[:, centers].min(axis=1)
                        quantized = min(quantized, np.dot(probabilities, nearest))
                    self.assertAlmostEqual(direct, irreducible + quantized)
                    if codes == 1:
                        self.assertAlmostEqual(direct, entropy(np.average(posterior, axis=0, weights=probabilities)))
                    if codes == 4:
                        self.assertAlmostEqual(direct, irreducible)
                    # The same strict helper scan exposes the selected code
                    # although the original source is placed after the query.
                    probes, rho = [], .37
                    for code in range(codes):
                        h = 0.
                        for _ in range(code):
                            h = rho * h + 1
                        probes.append(h)
                    actual, smoothed = 0., 0.
                    for i, code in enumerate(best_assignment):
                        decoded = int(np.argmin(abs(np.array(probes) - probes[code])))
                        q = best_centers[decoded]
                        positive = posterior[i] > 0
                        actual -= probabilities[i] * np.dot(posterior[i, positive], np.log(q[positive]))
                        q_smooth = (1 - 1e-6) * q + 1e-6 / classes
                        smoothed -= probabilities[i] * np.dot(posterior[i, positive], np.log(q_smooth[positive]))
                    self.assertAlmostEqual(actual, direct)
                    self.assertLessEqual(smoothed, actual - math.log(1 - 1e-6) + 1e-14)

    def test_finite_control_and_partial_arrival_optimum(self):
        # Existing strict serialization + constant probes makes the selected
        # configuration observable at the query without receiving its index.
        for codes, alpha, amplitude in itertools.product((1, 2, 4, 7), (.2, .6, 1.), (.5, 2.)):
            retention = .6
            helpers = list(range(codes - 1))
            query, source = codes - 1, codes
            levels = np.array([sum(retention ** k for k in range(j)) for j in range(codes)])
            risk = 0.
            intervals = np.linspace(-amplitude, -amplitude + 2 * amplitude * alpha, codes + 1)
            for code, (left, right) in enumerate(zip(intervals, intervals[1:])):
                for location in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
                    payload = (left + right) / 2 + (right - left) * location / 2
                    order = helpers[:code] + [query] + helpers[code:] + [source]
                    injection = np.zeros((codes + 1, 3))
                    injection[helpers, 2] = 1.
                    injection[source, :2] = payload, 1.
                    state = np.zeros(3)
                    observed = None
                    for index, site in enumerate(order):
                        if index:
                            state = retention * state + injection[order[index - 1]]
                        if site == query:
                            # A fresh anchor and reference preserve the code
                            # through arbitrary common affine normalization.
                            feature = np.r_[state, 1., 0.]
                            normalized = (feature - feature.mean()) / math.sqrt(feature.var() + .01) + .7
                            observed = (normalized[:3] - normalized[-1]) / (normalized[-2] - normalized[-1])
                    self.assertAlmostEqual(observed[1], 0.)
                    decoded_code = int(np.argmin(abs(levels - observed[2])))
                    self.assertEqual(decoded_code, code)
                    estimate = (intervals[code] + intervals[code + 1]) / 2
                    risk += alpha / codes / 2 * (payload - estimate) ** 2
            if alpha < 1:
                left, right = intervals[-1], amplitude
                for location in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
                    payload = (left + right) / 2 + (right - left) * location / 2
                    # The one arrived configuration puts source immediately
                    # before query. The same value/indicator read-out is exact.
                    feature = np.array([payload, 1., 0., 1., 0.])
                    normalized = (feature - feature.mean()) / math.sqrt(feature.var() + .01) + .7
                    recovered = (normalized[0] - normalized[-1]) / (normalized[1] - normalized[-1])
                    self.assertAlmostEqual(recovered, payload)
            self.assertAlmostEqual(risk, amplitude ** 2 * alpha ** 3 / (3 * codes ** 2))

    def test_mst_control_precision_attainment(self):
        # A chain of nearest-neighbour square gadgets has only m variable
        # edges, yet all 2^m MSTs are observed by an ordinary tree recurrence.
        # The payload source is separated by one hard wall in every tree.
        for changed in range(1, 7):
            junctions = [(j, j) for j in range(changed + 1)]
            helpers = [(j + 1, j) for j in range(changed)]
            backups = [(j, j + 1) for j in range(changed)]
            query = junctions[-1]
            wall, source = (changed + 1, changed), (changed + 2, changed)
            core = junctions + helpers + backups + [wall, source]
            # Complete the entire rectangular feature grid by a fixed pendant
            # forest. Every remaining grid edge is expensive and stays unused.
            vertices = list(itertools.product(range(changed + 3), range(changed + 1)))
            indices = {v: j for j, v in enumerate(vertices)}
            occupied = set(core)
            ready = deque(core)
            forest = []
            while ready:
                x = ready.popleft()
                for axis, sign in itertools.product((0, 1), (-1, 1)):
                    y = tuple(v + (sign if j == axis else 0) for j, v in enumerate(x))
                    if y in indices and y not in occupied:
                        occupied.add(y)
                        ready.append(y)
                        forest.append((0., x, y))
            core_edges = {frozenset((junctions[i], point)) for i in range(changed)
                          for point in (helpers[i], backups[i])}
            core_edges |= {frozenset((point, junctions[i + 1])) for i in range(changed)
                           for point in (helpers[i], backups[i])}
            core_edges |= {frozenset((query, wall)), frozenset((wall, source))}
            selected_edges = core_edges | {frozenset((x, y)) for _, x, y in forest}
            unused = []
            for x in vertices:
                for axis in (0, 1):
                    y = tuple(v + int(j == axis) for j, v in enumerate(x))
                    if y in indices and frozenset((x, y)) not in selected_edges:
                        unused.append((10., x, y))
            patterns = set()
            risk = 0.
            bins = 1 << changed
            for code, location in itertools.product(range(bins), (-1 / math.sqrt(3), 1 / math.sqrt(3))):
                unit = (code + .5 + .5 * location) / bins
                payload = 2 * unit - 1
                edges = []
                for i in range(changed):
                    edges.extend(((0., junctions[i], helpers[i]),
                                  (0., junctions[i], backups[i]),
                                  (1., helpers[i], junctions[i + 1])))
                    cost = 1 - .5 * math.sin((2 ** (changed - i)) * math.pi * unit)
                    edges.append((cost, backups[i], junctions[i + 1]))
                edges.extend(((0., query, wall), (0., wall, source)))
                edges.extend(forest + unused)
                for _, x, y in edges:
                    self.assertEqual(sum(abs(a - b) for a, b in zip(x, y)), 1)
                # Independent Kruskal selection, with fixed global edge priority.
                roots = list(range(len(vertices)))

                def find(i):
                    while roots[i] != i:
                        i = roots[i]
                    return i

                tree = [[] for _ in vertices]
                selected = []
                for edge_index in sorted(range(len(edges)), key=lambda k: (edges[k][0], k)):
                    _, x, y = edges[edge_index]
                    ix, iy = indices[x], indices[y]
                    rx, ry = find(ix), find(iy)
                    if rx != ry:
                        roots[rx] = ry
                        tree[ix].append(iy)
                        tree[iy].append(ix)
                        selected.append(edge_index)
                patterns.add(tuple(sorted(selected)))
                parent = {indices[query]: -1}
                order = [indices[query]]
                for x in order:
                    for y in tree[x]:
                        if y not in parent:
                            parent[y] = x
                            order.append(y)
                # Two probes per bit: helper and its lower-left junction.
                lanes = 2 * changed + 3
                injection = np.zeros((len(vertices), lanes))
                for i in range(changed):
                    injection[indices[helpers[i]], 2 * i] = 1.
                    injection[indices[junctions[i]], 2 * i + 1] = 1.
                injection[indices[source], -3:-1] = payload, 1.
                message = np.zeros_like(injection)
                arriving = np.zeros_like(injection)
                retention = .6
                for x in reversed(order):
                    gate = 0. if vertices[x] == wall else retention
                    message[x] = injection[x] + gate * arriving[x]
                    if parent[x] >= 0:
                        arriving[parent[x]] += message[x]
                observed = arriving[indices[query]]
                self.assertAlmostEqual(observed[-3], 0.)
                self.assertAlmostEqual(observed[-2], 0.)
                normalized = (observed - observed.mean()) / math.sqrt(observed.var() + .01) + .3
                contrast = normalized - normalized[-1]
                decoded = 0
                for i in range(changed):
                    ratio = contrast[2 * i] / contrast[2 * i + 1]
                    bit = int(ratio > 1)
                    self.assertAlmostEqual(ratio, 1 / retention if bit else retention)
                    decoded += bit << i
                self.assertEqual(decoded, code)
                estimate = -1 + 2 * (decoded + .5) / bins
                risk += (payload - estimate) ** 2 / (2 * bins)
            self.assertEqual(len(patterns), bins)
            self.assertAlmostEqual(risk, 1 / (3 * 4 ** changed))

    def test_adaptive_control_residual_attainment(self):
        # Actual strict scans generate each stage's code. Fresh lane groups
        # and identity residuals retain all earlier codes through normalization.
        for budgets in ((1, 1), (1, 2), (2, 1, 2), (3, 1)):
            total_bits = sum(budgets)
            bins = 1 << total_bits
            risk = 0.
            for index, location in itertools.product(range(bins), (-1 / math.sqrt(3), 1 / math.sqrt(3))):
                payload = -1 + 2 * (index + .5 + .5 * location) / bins
                query_feature = np.zeros(3 * len(budgets))
                offset = 0
                for stage, bits in enumerate(budgets):
                    codes = 1 << bits
                    digit = (index >> offset) & (codes - 1)
                    helpers = list(range(codes - 1))
                    query, source = codes - 1, codes
                    order = helpers[:digit] + [query] + helpers[digit:] + [source]
                    injection = np.zeros((codes + 1, 3))
                    injection[helpers, 2] = 1.
                    injection[source, :2] = payload, 1.
                    state = np.zeros(3)
                    for j, site in enumerate(order):
                        if j:
                            state = .6 * state + injection[order[j - 1]]
                        if site == query:
                            self.assertAlmostEqual(state[0], 0.)
                            self.assertAlmostEqual(state[1], 0.)
                            probe = state[2]
                    # Only the fresh group's new output is nonzero. Older
                    # groups have identity residuals; each has its own reference.
                    query_feature[3 * stage:3 * stage + 3] = probe, 1., 0.
                    query_feature = ((query_feature - query_feature.mean())
                                     / math.sqrt(query_feature.var() + .01) + .4 * stage)
                    offset += bits
                decoded, offset = 0, 0
                for stage, bits in enumerate(budgets):
                    probe, anchor, reference = query_feature[3 * stage:3 * stage + 3]
                    value = (probe - reference) / (anchor - reference)
                    levels = [(1 - .6 ** j) / (1 - .6) for j in range(1 << bits)]
                    decoded += int(np.argmin(np.abs(np.array(levels) - value))) << offset
                    offset += bits
                self.assertEqual(decoded, index)
                estimate = -1 + 2 * (decoded + .5) / bins
                risk += (payload - estimate) ** 2 / (2 * bins)
            self.assertAlmostEqual(risk, 1 / (3 * 4 ** total_bits))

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

    def test_finite_image_seed_without_margin(self):
        configurations = (
            ((0, 0, 0), (1, 1, 1), (ORDER_INF, ORDER_INF, ORDER_INF)),
            ((0, 0, 0), (1, 1, 1), (3, 0, ORDER_INF)),
            ((0, 0, 0), (2, 1, 1), (ORDER_INF, ORDER_INF, ORDER_INF)),
            ((0, 0, 0), (1, 2, 1), (ORDER_INF, ORDER_INF, ORDER_INF)),
            ((0, 0, 0), (1, 1, 2), (1, 3, ORDER_INF)),
            ((0, 1, 0), (1, 1, 1), (ORDER_INF, ORDER_INF, ORDER_INF)),
        )
        for height, width in itertools.product(range(1, 5), range(2, 6)):
            for row, col in itertools.product(range(height), range(1, width)):
                source, query = (row, col), (row, col - 1)
                mask = np.zeros((height, width), dtype=bool)
                mask[source] = mask[query] = True
                for (radii, pairs, prices), coupled in itertools.product(configurations, (False, True)):
                    value = np.zeros(mask.shape, dtype=np.int64)
                    derivative = np.full_like(value, ORDER_INF)
                    derivative[source] = 0
                    for j, (radius, count, beta) in enumerate(zip(radii, pairs, prices)):
                        value, derivative = order_block(value, derivative, mask, radius, count, beta, coupled)
                        expected = (0 if any(radii[:j + 1]) else
                                    finite_seed_order(mask.shape, source, pairs[:j + 1], prices[:j + 1], coupled))
                        self.assertEqual(derivative[query], expected,
                                         (mask.shape, source, radii, pairs, prices, coupled, j))
        # Every staircase with at least two edges attains the bulk law inside
        # its endpoint rectangle, including radius zero and both phase parities.
        for length, delta, pairs, beta, coupled in itertools.product(
                range(2, 20), (0, 1), (1, 2), (0, 1, ORDER_INF), (False, True)):
            points, mask = oriented_staircase(length, delta, 0)
            value = np.zeros(mask.shape, dtype=np.int64)
            derivative = np.full_like(value, ORDER_INF)
            derivative[points[0]] = 0
            for layers in range(1, 4):
                value, derivative = order_block(value, derivative, mask, 0, pairs, beta, coupled)
                deficit = (length + 1 - delta) // 2 + delta - (3 * pairs - 1) * layers
                expected = min(beta * h + 2 * max(0, deficit - h) for h in range(layers))
                self.assertEqual(derivative[points[-1]], expected)

    def test_exact_junction_footprint_and_progress(self):
        rng = np.random.default_rng(1207)
        configurations = ((3, ((1, 0), (0, 1)), ((-1, 0), (0, -1))),
                          (4, ((2, 0), (1, 1)), ((-1, -1), (0, -2))),
                          (3, (), ((-1, 0), (0, -1))))
        for size, steps1, steps2 in configurations:
            sites = list(itertools.product(range(size), repeat=2))
            index = {site: i for i, site in enumerate(sites)}
            count, eye = len(sites), np.eye(len(sites))

            def adjacency(step):
                matrix = np.zeros((count, count))
                for p, site in enumerate(sites):
                    child = tuple(a + b for a, b in zip(site, step))
                    if child in index:
                        matrix[index[child], p] = 1
                return matrix

            local = sum((adjacency(step) for step in ((0, 0), (1, -1), (-1, 0))),
                        np.zeros((count, count)))
            for irregular in (False, True):
                directions = [[adjacency(step) for step in steps] for steps in (steps1, steps2)]
                if irregular:
                    directions = [[matrix * (rng.random(matrix.shape) > .2) for matrix in group]
                                  for group in directions]
                a1, a2 = [sum(group, np.zeros((count, count))) for group in directions]
                for coupled, trial in itertools.product((False, True), range(20)):
                    if trial < 2:
                        mask = np.full(count, bool(trial))
                    elif trial < 4:
                        mask = (np.arange(count) == count // 2) if trial == 2 else (np.arange(count) != count // 2)
                    else:
                        mask = rng.random(count) > .45
                    m, wall = np.diag(mask), np.diag(~mask)

                    def phase_kernel(group):
                        groups = [sum(group, np.zeros((count, count)))] if coupled else group
                        result = np.zeros((count, count))
                        for matrix in groups:
                            term = matrix.copy()
                            for _ in range(count):
                                result += term
                                term = matrix @ m @ term
                        return result

                    q1, q2 = [phase_kernel(group) for group in directions]
                    junction = m @ a2 @ wall @ a1 @ m
                    enumerated = np.zeros((count, count), bool)
                    for x in np.flatnonzero(~mask):
                        incoming, outgoing = (a1[x] > 0) & mask, (a2[:, x] > 0) & mask
                        enumerated |= outgoing[:, None] & incoming[None, :]
                    np.testing.assert_array_equal(junction > 0, enumerated)
                    raw = eye + m @ (q1 + q2 @ q1) @ m
                    masked = eye + m @ (q1 + q2 @ m @ q1) @ m
                    inside = mask[:, None] & mask[None, :]
                    np.testing.assert_array_equal(raw[~inside], eye[~inside])
                    self.assertTrue(np.all(raw >= masked))
                    self.assertTrue(np.all((junction > 0) <= (raw > 0)))
                    if coupled:
                        # Independent matrix expansion checks the full wall
                        # factorization for the positive all-path carrier.
                        k1, k2 = m + m @ q1 @ m, m + m @ q2 @ m
                        np.testing.assert_allclose(raw - masked, k2 @ junction @ k1, atol=1e-10)
                    full = raw @ m @ local @ m
                    for tau in tuple(itertools.product((-1, 1), repeat=2)) + ((2, -3), (3, 3)):
                        potential = np.array(sites, dtype=float) @ tau
                        progress = potential[:, None] - potential[None, :]
                        phase_progress = [np.max(progress[(q > 0) & inside], initial=0.) for q in (q1, q2)]
                        extra = np.max(progress[junction > 0], initial=0.)
                        step_support = [np.max(progress[a > 0], initial=-math.inf) for a in (a1, a2)]
                        self.assertLessEqual(extra, max(0., sum(step_support)))
                        if steps1 == ((1, 0), (0, 1)):
                            self.assertLessEqual(extra, max(tau) - min(tau))
                            if tau[0] == tau[1]:
                                self.assertEqual(extra, 0)
                        local_support = max(np.dot(tau, step) for step in ((0, 0), (1, -1), (-1, 0)))
                        bound = local_support + sum(phase_progress) + extra
                        self.assertLessEqual(np.max(progress[full > 0], initial=0.), bound)

    def test_real_weighted_profiles_and_analytic_closure(self):
        # Retain independent attenuation variables before specializing to real
        # powers. Matrix evaluation is independent of the formal convolution.
        first = [[{(0, 0): 1., (1, 0): 2.}, {(0, 1): 3.}],
                 [{(1, 0): 1.}, {(0, 0): 2.}],
                 [{}, {(0, 2): 4.}]]
        second = [[{(0, 1): 2.}, {(0, 0): 1.}, {(1, 0): 1.}],
                  [{(0, 0): 3.}, {(2, 0): 2.}, {(0, 0): 1.}]]
        combined = [[{} for _ in range(2)] for _ in range(2)]
        for q, p, k in itertools.product(range(2), range(2), range(3)):
            for left, a in second[q][k].items():
                for right, b in first[k][p].items():
                    key = tuple(x + y for x, y in zip(left, right))
                    combined[q][p][key] = combined[q][p].get(key, 0.) + a * b

        for weights in ((.25, .5), (.3, math.sqrt(2)), (math.sqrt(2), math.pi / 5)):
            def cost(index):
                return math.fsum(x * y for x, y in zip(index, weights))

            def order(profile):
                return min(map(cost, profile), default=math.inf)

            def evaluate(profile, epsilon):
                return sum(a * epsilon ** cost(index) for index, a in profile.items())

            for q, p in itertools.product(range(2), repeat=2):
                profile = combined[q][p]
                kappa = min(order(second[q][k]) + order(first[k][p]) for k in range(3))
                self.assertAlmostEqual(order(profile), kappa)
                leading = sum(a for index, a in profile.items() if abs(cost(index) - kappa) < 1e-12)
                higher = {index: a for index, a in profile.items() if cost(index) > kappa + 1e-12}
                gap = min((cost(index) - kappa for index in higher), default=1.)
                for epsilon in (.001, .1, .8, 1.):
                    value = evaluate(profile, epsilon)
                    self.assertLessEqual(value / sum(profile.values()), epsilon ** kappa + 1e-14)
                    # Directly sum higher terms: avoids subtraction cancellation.
                    remainder = evaluate(higher, epsilon)
                    self.assertLessEqual(remainder, sum(higher.values()) * epsilon ** (kappa + gap) + 1e-14)
                    self.assertAlmostEqual(value, leading * epsilon ** kappa + remainder)
            for epsilon in (.001, .2, 1.):
                left = np.array([[evaluate(e, epsilon) for e in row] for row in second])
                right = np.array([[evaluate(e, epsilon) for e in row] for row in first])
                actual = np.array([[evaluate(e, epsilon) for e in row] for row in combined])
                np.testing.assert_allclose(actual, left @ right, atol=1e-14)

        # A noninteger gap needs its actual Delta, not a unit-order remainder.
        for epsilon in (1e-3, 1e-6, 1e-12):
            value = 2 * epsilon ** .4 + 3 * epsilon ** .7
            remainder = value - 2 * epsilon ** .4
            self.assertAlmostEqual(remainder / epsilon ** .7, 3., places=10)

        # The full nonlinear derivative includes original-input gates and RMS
        # normalization. Distinct monomials at the same weighted degree add;
        # cancellation on one parameter hyperplane raises the leading order.
        for rate, theta, source in itertools.product((.5, math.sqrt(2) / 2), (-2., 1., 3.), (.3, 1.1)):
            def tangent(epsilon):
                z0, z1, z2 = epsilon ** rate, epsilon ** (2 * rate), epsilon ** (math.pi / 4)
                u = source + 1e-25j
                carrier = (theta * z0 ** 2 - z1) * u + 2 * z0 * z1 * u ** 2
                reference = 1 + z2 * u
                output = np.tanh((1 + .2 * u) * carrier) / np.sqrt(.3 + .5 * (carrier ** 2 + reference ** 2))
                return output.imag / 1e-25

            kappa = (3 if theta == 1 else 2) * rate
            coefficient = ((2 * (2 * source + .6 * source ** 2)) if theta == 1
                           else (theta - 1) * (1 + .4 * source)) / math.sqrt(.8)
            epsilon = 1e-12
            small, large = tangent(epsilon), tangent(3 * epsilon)
            self.assertAlmostEqual(small / epsilon ** kappa, coefficient, delta=2e-5 * abs(coefficient))
            self.assertAlmostEqual(math.log(large / small) / math.log(3), kappa, delta=2e-5)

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

    def test_all_path_gain_efficiency_and_variational_identity(self):
        edges = {0: [(1, .4), (2, .6)], 1: [(3, .7), (6, .2)],
                 2: [(3, .3), (4, .5)], 3: [(5, .6), (6, .4)], 4: [(5, .8)]}
        paths = []

        def visit(node, vertices, probability, gain):
            if node not in edges:
                paths.append((vertices + (node,), probability, gain))
                return
            total = sum(weight for _, weight in edges[node])
            for child, weight in edges[node]:
                visit(child, vertices + (node,), probability * weight / total, gain * total)

        visit(0, (), 1., 1.)
        probabilities = np.array([p for _, p, _ in paths])
        gains = np.array([g for _, _, g in paths])
        success = np.array([vertices[-1] == 5 for vertices, _, _ in paths])
        self.assertAlmostEqual(probabilities.sum(), 1)
        transfer = probabilities[success] @ gains[success]
        propagated = np.zeros(7)
        propagated[0] = 1
        for parent, outgoing in edges.items():
            for child, weight in outgoing:
                propagated[child] += weight * propagated[parent]
        self.assertAlmostEqual(transfer, propagated[5])
        optimum = probabilities[success] * gains[success] / transfer
        trial = np.arange(1., len(optimum) + 1)
        trial /= trial.sum()
        objective = trial @ np.log(gains[success]) - np.sum(trial * np.log(trial / probabilities[success]))
        self.assertAlmostEqual(math.log(transfer) - objective, np.sum(trial * np.log(trial / optimum)))
        v = np.zeros(7)
        v[5] = 1
        for parent in sorted(edges, reverse=True):
            total = sum(weight for _, weight in edges[parent])
            v[parent] = sum(weight * v[child] / total for child, weight in edges[parent])
        self.assertAlmostEqual(v[0], probabilities[success].sum())
        conditioned = np.where(success, probabilities / v[0], 0.)
        self.assertAlmostEqual(np.abs(conditioned - probabilities).sum() / 2, 1 - v[0])
        local_kl = 0.
        for (vertices, _, _), mass in zip(paths, conditioned):
            if not mass:
                continue
            path_cost = 0.
            for parent, child in zip(vertices, vertices[1:]):
                total = sum(weight for _, weight in edges[parent])
                probability = dict(edges[parent])[child] / total
                conditional_probability = probability * v[child] / v[parent]
                path_cost += math.log(conditional_probability / probability)
            local_kl += mass * path_cost
        self.assertAlmostEqual(local_kl, -math.log(v[0]))
        self.assertGreater(v[0], probabilities[success].max())  # actual multi-path compensation
        for t in (trial, optimum, np.full(len(optimum), 1 / len(optimum))):
            self.assertGreaterEqual(np.sum(t * np.log(t / probabilities[success])), -math.log(v[0]) - 1e-14)

    def test_positive_response_resolvent(self):
        for matrix in (np.array([[.1, .7], [.2, .05]]),
                       np.array([[0., 5.], [0., 0.]]),
                       np.array([[.1, .2, .1], [.3, .05, .1], [.1, .2, .15]])):
            dimension, side = len(matrix), 15
            response = np.zeros((side,) * dimension + (dimension,))
            for site in itertools.product(range(side), repeat=dimension):
                for axis in range(dimension):
                    if site[axis]:
                        predecessor = list(site)
                        predecessor[axis] -= 1
                        response[site + (axis,)] = 1 + matrix[axis] @ response[tuple(predecessor)]
            envelope = np.linalg.solve(np.eye(dimension) - matrix, np.ones(dimension))
            self.assertTrue(np.all(response <= envelope + 1e-13))
            partial, power = np.zeros(dimension), np.ones(dimension)
            for _ in range(side - 1):
                partial += power
                power = matrix @ power
            self.assertTrue(np.all(response[(-1,) * dimension] >= partial - 1e-13))
            self.assertTrue(np.all(envelope - response[(-1,) * dimension] < 1e-3))
        self.assertGreater(np.linalg.norm(np.array([[0., 5.], [0., 0.]]), 1), 1)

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

    def test_joint_decoding_budget_curve(self):
        cases = ((0.,), (.2,), (.8,), (0., 0.), (0., .2, .5), (.15, .4, .8), (1.5, .2))
        for bounds, lip, diameter, amplitude in itertools.product(cases, (0., .2, 1., 3.),
                                                                 (0., .2, 2., 20.), (.5, 2.)):
            sharp, chi, radius = decoding_budget_curve(amplitude, bounds, lip, diameter)
            slopes = np.minimum(1., lip * np.array(bounds))
            deficits = 1 - slopes
            if np.any(deficits == 0):
                chosen = int(np.argmin(deficits))
                slopes, deficits, centers = np.array([1.]), np.array([0.]), np.array([0.])
                active_bounds = np.array([bounds[chosen]])
            else:
                active_bounds = np.array(bounds)
                if radius >= amplitude * (1 - chi):
                    widths = 2 * amplitude * chi / deficits
                    centers = -amplitude + np.cumsum(widths) - widths / 2
                else:
                    threshold = radius * chi / (1 - chi)
                    widths = 2 * threshold / deficits
                    centers = -radius - threshold + np.cumsum(widths) - widths / 2
            if lip > 0:
                self.assertTrue(np.all(slopes / lip <= active_bounds + 1e-12))
                self.assertLessEqual(2 * radius / lip, diameter + 1e-12)
            # Integrate the attaining clipped affine carriers independently.
            # Add every clipping and equal-loss breakpoint, then two-point
            # Gauss integration is exact on each quadratic piece.
            breaks = {-amplitude, amplitude}
            for slope, deficit, center in zip(slopes, deficits, centers):
                if slope:
                    for sign in (-1, 1):
                        point = (sign * radius - deficit * center) / slope
                        if -amplitude < point < amplitude:
                            breaks.add(float(point))
            coarse = sorted(breaks)
            for left, right in zip(coarse, coarse[1:]):
                middle = (left + right) / 2
                raw = slopes * middle + deficits * centers
                linear = np.where(abs(raw) <= radius, slopes, 0.)
                constant = np.where(abs(raw) <= radius, deficits * centers, np.clip(raw, -radius, radius))
                for i, j in itertools.combinations(range(len(slopes)), 2):
                    for a, b in ((linear[i] - linear[j], constant[i] - constant[j]),
                                 (2 - linear[i] - linear[j], -constant[i] - constant[j])):
                        if abs(a) > 1e-14:
                            point = -b / a
                            if left < point < right:
                                breaks.add(float(point))
            direct = 0.
            intervals = sorted(breaks)
            for left, right in zip(intervals, intervals[1:]):
                for location in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
                    u = (left + right) / 2 + (right - left) * location / 2
                    predictions = np.clip(slopes * u + deficits * centers, -radius, radius)
                    direct += (right - left) / (4 * amplitude) * np.min((u - predictions) ** 2)
            self.assertAlmostEqual(direct, sharp, places=11)
            # A second independent calculation integrates the universal
            # sublevel-set measure bound, rather than a specific carrier.
            levels = {0., amplitude, amplitude * chi, amplitude - radius}
            if chi < 1:
                threshold = radius * chi / (1 - chi)
                if 0 < threshold < amplitude:
                    levels.add(threshold)
            integrated = 0.
            levels = sorted(levels)
            for left, right in zip(levels, levels[1:]):
                for location in (-1 / math.sqrt(3), 1 / math.sqrt(3)):
                    t = (left + right) / 2 + (right - left) * location / 2
                    cdf = min(1., (radius + t) / amplitude, t / (amplitude * chi) if chi else math.inf)
                    integrated += (right - left) / 2 * 2 * t * (1 - cdf)
            self.assertAlmostEqual(integrated, sharp, places=11)
            for scale in (1e-5, 1e5):
                transformed = decoding_budget_curve(amplitude, np.array(bounds) * scale,
                                                    lip / scale, diameter * scale)[0]
                self.assertAlmostEqual(transformed, sharp, places=11)

    def test_metric_readout_regression(self):
        rng = np.random.default_rng(809)
        source = np.array([-1., .3, 2.1])
        weights = np.array([.1, .2, .7])
        mean = np.dot(weights, source)
        variance = np.dot(weights, (source - mean) ** 2)
        for width, dimension, turns, lip in itertools.product((1, 3, 7), (3, 5), (0, 2, 5), (.1, 1., 10.)):
            coefficient = .7 * float(dimension - 1) ** (-turns)
            carrier = np.full(width, coefficient)
            features = source[:, None] * carrier
            fitted, noise, dual = lipschitz_regression(features, source, weights, lip)
            rate = min(1., lip * np.linalg.norm(carrier))
            expected = mean + rate * (source - mean)
            np.testing.assert_allclose(fitted, expected, atol=2e-9)
            self.assertAlmostEqual(noise, 0.)
            error = np.dot(weights, (source - fitted) ** 2)
            self.assertAlmostEqual(error, variance * (1 - rate) ** 2)
            self.assertAlmostEqual(error, dual, places=9)
        for count, trial, lip in itertools.product((3, 4), range(4), (0., .4, 1.3)):
            features = rng.normal(size=(count, 2))
            target = rng.normal(size=count)
            weights = rng.uniform(.2, 1, count)
            weights /= weights.sum()
            fitted, noise, dual = lipschitz_regression(features, target, weights, lip)
            distance = np.linalg.norm(features[:, None] - features[None, :], axis=-1)
            self.assertTrue(np.all(abs(fitted[:, None] - fitted[None, :]) <= lip * distance + 1e-8))
            self.assertAlmostEqual(np.dot(weights, (target - fitted) ** 2), noise + dual, places=8)
            extended = np.min(fitted[None, :] + lip * distance, axis=1)
            np.testing.assert_allclose(extended, fitted, atol=1e-8)
            if lip == 0:
                np.testing.assert_allclose(fitted, np.dot(weights, target), atol=1e-8)
        # Coincident features retain their conditional target variance.
        features = np.array([[0.], [0.], [1.], [1.]])
        target, weights = np.array([-1., 1., -1., 1.]), np.array([.1, .3, .2, .4])
        fitted, noise, dual = lipschitz_regression(features, target, weights, 10.)
        self.assertAlmostEqual(dual, 0.)
        self.assertAlmostEqual(np.dot(weights, (target - fitted) ** 2), noise)
        # The normalized feature interface has a bounded range; its head only
        # pays for the coefficient in that interface's actual subspace.
        for channels, centered, epsilon, scale in itertools.product((1, 3, 8), (False, True),
                                                                   (1e-5, .3), (0., .5, 5.)):
            projection = np.eye(channels) - (np.ones((channels, channels)) / channels if centered else 0.)
            x = scale * rng.normal(size=channels)
            z = projection @ x
            q = np.dot(z, z) / channels
            normalized = z / math.sqrt(q + epsilon)
            jacobian = (np.eye(channels) / math.sqrt(q + epsilon)
                        - np.outer(z, z) / (channels * (q + epsilon) ** 1.5)) @ projection
            self.assertLessEqual(np.linalg.norm(normalized), math.sqrt(channels) + 1e-12)
            self.assertLessEqual(np.linalg.norm(jacobian, 2), epsilon ** -.5 + 1e-10)
            gain, head = rng.normal(size=(2, channels))
            coefficient = projection @ (gain * head)
            self.assertAlmostEqual(np.dot(head, gain * normalized), np.dot(coefficient, normalized))
        # Logistic loss has the same metric flow, with Bernoulli entropy in
        # place of the quadratic node penalty. Construct independent KKT data.
        rng = np.random.default_rng(929)
        for count, lip in itertools.product((3, 5), (.2, 1.)):
            x = np.linspace(-1, 1, count)
            distance = abs(x[:, None] - x[None, :])
            weights = rng.uniform(.1, 1, count)
            weights /= weights.sum()
            scores = lip * x + .2
            q = 1 / (1 + np.exp(-scores))
            flow = np.zeros((count, count))
            scale = np.min(weights * np.minimum(q, 1 - q)) / 8
            for i in range(count - 1):
                flow[i + 1, i] = scale * rng.uniform(.2, .8)
            balance = flow.sum(axis=1) - flow.sum(axis=0)
            posterior = q + balance / weights
            self.assertTrue(np.all((posterior > 0) & (posterior < 1)))
            primal = np.dot(weights, np.logaddexp(0, scores) - posterior * scores)
            dual = sum(w * entropy([p, 1 - p]) for w, p in zip(weights, q)) - lip * np.sum(flow * distance)
            self.assertAlmostEqual(primal, dual)
            # A zero-slope head uses prior entropy; an unconstrained head uses
            # the mean conditional entropy.
            prior = np.dot(weights, posterior)
            score = math.log(prior / (1 - prior))
            self.assertAlmostEqual(np.dot(weights, np.logaddexp(0, score) - posterior * score),
                                   entropy([prior, 1 - prior]))
            logits = np.log(posterior / (1 - posterior))
            self.assertAlmostEqual(np.dot(weights, np.logaddexp(0, logits) - posterior * logits),
                                   sum(w * entropy([p, 1 - p]) for w, p in zip(weights, posterior)))
        # Deterministic opposite labels: every finite slope has active coupling.
        for lip in (0., .2, 2.):
            weights = np.array([.3, .7])
            left, right = -80., 80.
            for _ in range(100):
                center = (left + right) / 2
                q = 1 / (1 + np.exp(-np.array([center, center + lip])))
                if np.dot(weights, q) < .7:
                    left = center
                else:
                    right = center
            scores = np.array([center, center + lip])
            multiplier = weights[0] * q[0]
            np.testing.assert_allclose(q, [multiplier / .3, 1 - multiplier / .7], atol=1e-14)
            primal = np.dot(weights, np.logaddexp(0, scores) - np.array([0., 1.]) * scores)
            dual = sum(w * entropy([p, 1 - p]) for w, p in zip(weights, q)) - lip * multiplier
            self.assertAlmostEqual(primal, dual)

    def test_metric_margin_conflict_cut(self):
        rng = np.random.default_rng(917)
        for count, trial, lip, margin in itertools.product(range(3, 8), range(6), (0., .5, 2.), (.2, .7)):
            features = rng.integers(-1, 2, size=(count, 2)).astype(float)
            labels = rng.choice((-1., 1.), count)
            weights = rng.uniform(.1, 1, count)
            weights /= weights.sum()
            distances = np.linalg.norm(features[:, None] - features[None, :], axis=-1)
            conflict = (labels[:, None] != labels[None, :]) & (lip * distances < 2 * margin)
            positive, negative = np.flatnonzero(labels > 0), np.flatnonzero(labels < 0)
            reaches = [{k for k, i in enumerate(positive) if conflict[i, j]} for j in negative]
            cut = terminal_flow(weights[positive], reaches, weights[negative]).sum()
            best, removed = math.inf, None
            for bits in range(1 << count):
                lost = np.array([bool(bits & (1 << i)) for i in range(count)])
                keep = ~lost
                if not np.any(conflict & keep[:, None] & keep[None, :]):
                    mass = weights[lost].sum()
                    if mass < best:
                        best, removed = mass, lost
            self.assertAlmostEqual(cut, best)
            keep = np.flatnonzero(~removed)
            # McShane's explicit extension attains the cut error.
            scores = np.min(margin * labels[keep][None, :] + lip * distances[:, keep], axis=1)
            self.assertTrue(np.all(abs(scores[:, None] - scores[None, :]) <= lip * distances + 1e-10))
            actual = weights[labels * scores < margin - 1e-9].sum()
            self.assertAlmostEqual(actual, best)
        # Equality in the separation threshold is feasible for both labels.
        for lip, expected in ((0., .2), (.99, .2), (1., 0.)):
            reaches = [{0}] if lip < 1 else [set()]
            cut = terminal_flow([.2], reaches, [.8]).sum()
            self.assertAlmostEqual(cut, expected)

    def test_latent_context_recovery(self):
        # General (possibly singular) source covariance: reconstruct from the
        # independent latent normals, rather than reuse the Schur formula.
        rng = np.random.default_rng(1212)
        for rank, kind, width, noise_kind in itertools.product((1, 3, 5), range(3), (1, 3, 7), range(3)):
            latent = (0, 1, rank)[kind]
            nuisance = (0, 1, width)[noise_kind]
            source = rng.normal(size=(rank, latent))
            noise = rng.normal(size=(width, nuisance))
            carrier = rng.normal(size=(width, rank))
            prior = source @ source.T
            sigma = noise @ noise.T
            total = carrier @ prior @ carrier.T + sigma
            formula = prior - prior @ carrier.T @ np.linalg.pinv(total) @ carrier @ prior
            observation = np.concatenate((carrier @ source, noise), axis=1)
            source_map = np.concatenate((source, np.zeros((rank, nuisance))), axis=1)
            remaining = np.eye(latent + nuisance) - np.linalg.pinv(observation) @ observation
            oracle = source_map @ remaining @ source_map.T
            np.testing.assert_allclose(formula, oracle, atol=3e-9)
            mean, bias = rng.normal(size=rank), rng.normal(size=width)
            observed = observation @ rng.normal(size=latent + nuisance) + carrier @ mean + bias
            decoded = mean + prior @ carrier.T @ np.linalg.pinv(total) @ (observed - bias - carrier @ mean)
            independent = mean + source_map @ np.linalg.pinv(observation) @ (observed - bias - carrier @ mean)
            np.testing.assert_allclose(decoded, independent, atol=3e-9)

        # Two sign contexts have identical carrier marginals. Without context
        # the posterior mean is zero, even for noiseless full-rank components.
        nodes, mass = np.polynomial.hermite.hermgauss(8)
        mass /= math.sqrt(math.pi)
        for variance, gain, interference in itertools.product((.3, 1., 2.), (.2, 1., 3.), (0., .1, 2.)):
            total = variance * gain ** 2 + interference
            error = variance - variance ** 2 * gain ** 2 / total
            component_risk, hidden, actual = 0., 0., 0.
            for sign, i, j in itertools.product((-1, 1), range(8), range(8)):
                u, noise = math.sqrt(2 * variance) * nodes[i], math.sqrt(2 * interference) * nodes[j]
                z = sign * gain * u + noise
                conditional_mean = variance * sign * gain / total * z
                weight = .5 * mass[i] * mass[j]
                component_risk += weight * (u - conditional_mean) ** 2
                hidden += weight * conditional_mean ** 2
                actual += weight * u ** 2
            self.assertAlmostEqual(component_risk, error)
            self.assertAlmostEqual(actual, variance)
            self.assertAlmostEqual(component_risk + hidden, actual)
        # Unequal, shifted Gaussian components: integrate the prior-times-
        # likelihood density independently to check posterior mean/covariance.
        nodes, mass = np.polynomial.hermite.hermgauss(64)
        mass /= math.sqrt(math.pi)
        prior_mass = np.array([.3, .7])
        means, variance = np.array([-.3, .8]), np.array([.7, 1.1])
        gains, biases, noise = np.array([.4, -1.1]), np.array([.2, -.6]), np.array([.8, 1.3])
        total = variance * gains ** 2 + noise
        component_cov = variance - variance ** 2 * gains ** 2 / total
        for z in (-2., -.4, 0., .7, 2.5):
            raw, weights = [], []
            for c in range(2):
                u = means[c] + math.sqrt(2 * variance[c]) * nodes
                likelihood = np.exp(-(z - biases[c] - gains[c] * u) ** 2 / (2 * noise[c])) / math.sqrt(noise[c])
                raw.extend(u)
                weights.extend(prior_mass[c] * mass * likelihood)
            raw, weights = np.array(raw), np.array(weights)
            weights /= weights.sum()
            actual_mean = np.dot(weights, raw)
            actual_cov = np.dot(weights, (raw - actual_mean) ** 2)
            context_mass = prior_mass * np.exp(-(z - biases - gains * means) ** 2 / (2 * total)) / np.sqrt(total)
            context_mass /= context_mass.sum()
            component_mean = means + variance * gains / total * (z - biases - gains * means)
            predicted_mean = np.dot(context_mass, component_mean)
            predicted_cov = np.dot(context_mass, component_cov + (component_mean - predicted_mean) ** 2)
            self.assertAlmostEqual(actual_mean, predicted_mean, places=11)
            self.assertAlmostEqual(actual_cov, predicted_cov, places=11)

        # A single actual decoder must handle cross-context fibers. Compare
        # pairwise modulus to direct compatible-observation target intervals.
        for amplitude, gain, code in itertools.product((.7, 2.), (.4, 1.5), (.2, 2.)):
            configurations = list(itertools.product((-1, 1), (-amplitude, 0., amplitude)))
            target = np.array([u for c, u in configurations])
            carrier = np.array([c * gain * u for c, u in configurations])
            for supplied in (False, True):
                features = (np.array([[code * c, z] for (c, u), z in zip(configurations, carrier)])
                            if supplied else carrier[:, None])
                candidates = list(features)
                candidates += [(a + b) / 2 for a, b in itertools.combinations(features, 2)]
                distance = np.linalg.norm(features[:, None] - features[None, :], axis=-1)
                for resolution in (0., .7 * code, code, gain * amplitude / 2, gain * amplitude, 3.):
                    pairs = distance <= 2 * resolution + 1e-12
                    omega = np.max(abs(target[:, None] - target[None, :])[pairs])
                    direct = 0.
                    for observation in candidates:
                        compatible = target[np.linalg.norm(features - observation, axis=1) <= resolution + 1e-12]
                        if len(compatible):
                            center = (compatible.min() + compatible.max()) / 2
                            direct = max(direct, np.max((compatible - center) ** 2))
                    self.assertAlmostEqual(direct, omega ** 2 / 4)
                    if not supplied or resolution >= code:
                        self.assertAlmostEqual(direct, amplitude ** 2)
                    elif resolution == 0:
                        self.assertEqual(direct, 0.)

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
