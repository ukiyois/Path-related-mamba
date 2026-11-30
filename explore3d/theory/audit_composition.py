"""CPU-only support audit of additive and composed scan blocks. No training.

Without --data, prints a scalar counterexample. With --data, reads only the
400 TEST maps and the cached 6000 queries; it never reads training arrays.
All scan phases are masked to free space, including intermediate readouts.
The result is potential support with nonzero gates, not prediction accuracy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

FAMILIES = ("axis", "legacy_b0", "pair_union", "legacy_pair", "all_union", "legacy_groups")


def ray(source, free, axis, sign, strict=False):
    """One directional line recurrence, inclusive or excluding its current input."""
    values = np.moveaxis(source, axis, -1).copy()
    mask = np.moveaxis(free, axis, -1)
    indices = range(1, values.shape[-1]) if sign > 0 else range(values.shape[-1] - 2, -1, -1)
    for i in indices:
        values[..., i] |= values[..., i - sign] & mask[..., i]
    if strict:
        output = np.zeros_like(values)
        if sign > 0:
            output[..., 1:] = values[..., :-1] & mask[..., 1:]
        else:
            output[..., :-1] = values[..., 1:] & mask[..., :-1]
        values = output
    return np.moveaxis(values, -1, axis)


def axis_phase(source, free, sign, strict=False):
    return ray(source, free, 1, sign, strict) | ray(source, free, 2, sign, strict)


def orthant(source, free, signs, strict=False):
    flips = tuple(i + 1 for i, sign in enumerate(signs) if sign < 0)
    values = np.flip(source, flips).copy()
    mask = np.flip(free, flips)
    height, width = source.shape[-2:]
    for front in range(height + width - 1):
        rows = np.arange(max(0, front - width + 1), min(height, front + 1))
        cols = front - rows
        update = values[:, rows, cols].copy()
        take = rows > 0
        update[:, take] |= values[:, rows[take] - 1, cols[take]]
        take = cols > 0
        update[:, take] |= values[:, rows[take], cols[take] - 1]
        values[:, rows, cols] = update & mask[:, rows, cols]
    if strict:
        output = np.zeros_like(values)
        output[:, 1:] |= values[:, :-1]
        output[:, :, 1:] |= values[:, :, :-1]
        values = output & mask
    return np.flip(values, flips)


def pair_composed(source, free, signs):
    forward = orthant(source, free, signs, strict=True)
    return forward | orthant(forward, free, tuple(-s for s in signs), strict=True)


def closure(source, free, family):
    if family == "axis":
        return source | axis_phase(source, free, 1) | axis_phase(source, free, -1)
    if family == "legacy_b0":
        forward = axis_phase(source, free, 1, strict=True)
        return source | forward | axis_phase(forward, free, -1, strict=True)
    if family == "pair_union":
        return orthant(source, free, (1, 1)) | orthant(source, free, (-1, -1))
    if family == "legacy_pair":
        return source | pair_composed(source, free, (1, 1))
    if family == "all_union":
        return (orthant(source, free, (1, 1)) | orthant(source, free, (-1, -1))
                | orthant(source, free, (1, -1)) | orthant(source, free, (-1, 1)))
    if family == "legacy_groups":
        return source | pair_composed(source, free, (1, 1)) | pair_composed(source, free, (-1, 1))
    raise ValueError(family)


def dilate(source, free, radius):
    padded = np.pad(source, ((0, 0), (radius, radius), (radius, radius)))
    result = np.zeros_like(source)
    height, width = source.shape[-2:]
    for y in range(2 * radius + 1):
        for x in range(2 * radius + 1):
            result |= padded[:, y:y + height, x:x + width]
    return result & free


def scalar_phase(source, retention, reverse=False):
    """Exactly h(i+1,j)=a*h(i,j)+u(i,j), and its column counterpart."""
    if reverse:
        return scalar_phase(source[::-1, ::-1], retention)[::-1, ::-1]
    h, v = np.zeros_like(source), np.zeros_like(source)
    for i in range(1, source.shape[0]):
        h[i] = retention * h[i - 1] + source[i - 1]
    for j in range(1, source.shape[1]):
        v[:, j] = retention * v[:, j - 1] + source[:, j - 1]
    return h + v


def witness():
    source = np.zeros((5, 5))
    source[0, 2] = 1.
    forward = scalar_phase(source, .5)
    composed = scalar_phase(forward, .5, reverse=True)
    assert forward[2, 0] == 0. and composed[2, 0] == .25
    source = np.zeros((5, 5))
    source[0, 0] = 1.
    forward_main = scalar_phase(source, .5)
    composed_main = scalar_phase(forward_main, .5, reverse=True)
    assert forward_main[2, 2] == 0. and composed_main[2, 2] == 0.
    # Closing recurrence gates at a wall does not mask the intermediate state
    # used as the reverse phase's fresh input. An arrival at a wall can return
    # along a different axis without ever multiplying by that wall's gate.
    mask = np.array([[False, True], [True, False]])
    source = np.zeros((2, 2))
    source[0, 1] = 1.

    def gated_phase(value, reverse=False):
        if reverse:
            flipped = value[::-1, ::-1]
            gates = .5 * mask[::-1, ::-1]
        else:
            flipped, gates = value, .5 * mask
        h, v = np.zeros_like(value), np.zeros_like(value)
        h[1] = gates[0] * h[0] + flipped[0]
        v[:, 1] = gates[:, 0] * v[:, 0] + flipped[:, 0]
        result = h + v
        return result[::-1, ::-1] if reverse else result

    intermediate = gated_phase(source)
    unmasked = gated_phase(intermediate, True)[1, 0]
    masked = gated_phase(intermediate * mask, True)[1, 0]
    assert unmasked == 1. and masked == 0.
    return dict(retention=.5, source=[0, 2], bend=[2, 2], target=[2, 0],
                forward=0., composed=.25, mixed_state_at_gain_half=.125,
                positive_positive_corner_response=0.,
                zero_wall_gate_unmasked_intermediate=float(unmasked),
                zero_wall_gate_masked_intermediate=float(masked))


def citymap(data, cache):
    with np.load(data) as z:
        free = z["arr_8"] > 0
        goal = z["arr_9"][:, 0] > 0
    with np.load(cache) as z:
        starts, turns, switches = z["starts2"], z["turns2"], z["switches2"]
    index = np.arange(len(free))[:, None], starts[..., 0], starts[..., 1]
    expected = {"axis": turns[index], "all_union": switches[index]}
    results, mismatches = {}, 0
    for radius in (0, 1):
        for family in FAMILIES:
            reached = goal.copy()
            rows = {}
            for layer in range(1, 9):
                inputs = dilate(reached, free, radius) if radius else reached
                reached = closure(inputs, free, family) | reached
                if layer in (1, 2, 4, 8):
                    selected = reached[index]
                    rows[layer] = float(selected.mean())
                    if radius == 0 and family in expected:
                        depth = expected[family]
                        target = (depth >= 0) & (depth + 1 <= layer)
                        mismatches += int((selected != target).sum())
            results[f"{family}_r{radius}"] = rows
            print(f"{family} R={radius}: {rows}", flush=True)
    assert mismatches == 0, f"primitive families disagree with the cached BFS: {mismatches}"
    return dict(test_maps=len(free), queries=int(starts.shape[0] * starts.shape[1]),
                primitive_bfs_mismatches=mismatches, reach=results,
                assumptions="Confined phases, nonzero reverse gain; support envelope, not learned accuracy.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = dict(witness=witness())
    if args.data:
        result["citymap"] = citymap(args.data, args.cache or args.data.with_name("citymap_eval_v1.npz"))
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
