"""Paired scene and capture-level analysis for the real stereo evaluation."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


SCOPES = ("all", "sceneflow_range", "representable")
CONTRAST = ("0.3-1|low", "0-0.03|low", "0.3-1|high", "0-0.03|high")


def capture(dataset, scene):
    if dataset == "eth3d":
        return re.sub(r"_\d+[ls]$", "", scene)
    return {"MotorcycleE": "Motorcycle", "PianoL": "Piano",
            "PlaytableP": "Playtable"}.get(scene, scene)


def records(result, dataset, name):
    scenes = result["datasets"][dataset]["scenes"]
    if name in SCOPES:
        return {scene: values[name] for scene, values in scenes.items()}
    return {scene: values["cells"][name] for scene, values in scenes.items()}


def summarize(pairs, dataset, name):
    sample = []
    for iso, routed in pairs:
        left, right = records(iso, dataset, name), records(routed, dataset, name)
        if set(left) != set(right):
            raise ValueError(f"Mismatched scenes in {dataset}")
        data = []
        for scene in sorted(left):
            a, b = left[scene], right[scene]
            if a["n"] != b["n"]:
                raise ValueError(f"Mismatched support in {dataset}, {scene}, {name}")
            if a["n"]:
                data.append((scene, a["n"], a["absolute_error"], b["absolute_error"], a["bad"], b["bad"]))
        sample.append(data)
    if not sample[0]:
        return dict(pixels=0, scenes=0, captures=0)
    if any([(r[0], r[1]) for r in s] != [(r[0], r[1]) for r in sample[0]] for s in sample[1:]):
        raise ValueError(f"Seed-dependent support in {dataset}, {name}")
    array = np.asarray([[r[1:] for r in s] for s in sample], dtype=np.float64)
    scene_ids = [r[0] for r in sample[0]]
    seed_totals = array.sum(axis=1)
    iso_epe, routed_epe = (seed_totals[:, i] / seed_totals[:, 0] for i in (1, 2))
    iso_bad, routed_bad = (seed_totals[:, i] / seed_totals[:, 0] for i in (3, 4))
    offsets = (array[:, :, 1] - array[:, :, 2]) / array[:, :, 0]
    groups = {}
    for scene, i in zip(scene_ids, range(len(scene_ids))):
        groups.setdefault(capture(dataset, scene), []).append(i)
    cluster_samples = np.stack([offsets[:, members].mean(axis=1) for members in groups.values()], axis=1)
    rng = np.random.default_rng(820)
    index = rng.integers(len(groups), size=(10000, len(groups)))
    boot = cluster_samples.mean(axis=0)[index].mean(axis=1)
    return dict(pixels=int(seed_totals[0, 0]), scenes=len(scene_ids), captures=len(groups),
                epe=dict(iso=iso_epe.tolist(), routed=routed_epe.tolist(),
                         iso_minus_routed=(iso_epe - routed_epe).tolist()),
                bad_fraction=dict(iso=iso_bad.tolist(), routed=routed_bad.tolist()),
                capture_mean_delta=float(cluster_samples.mean()),
                capture_bootstrap_ci95=(np.quantile(boot, (0.025, 0.975)).tolist() if len(groups) >= 2 else None),
                capture_deltas={group: cluster_samples[:, i].tolist() for i, group in enumerate(groups)})


def contrast_support(dataset, scenes):
    by_capture = {}
    for name, row in scenes.items():
        if all(row["cells"][cell] for cell in CONTRAST):
            by_capture.setdefault(capture(dataset, name), []).append(name)
    pixels = {cell: sum(scenes[name]["cells"][cell] for names in by_capture.values() for name in names)
              for cell in CONTRAST}
    return by_capture, pixels


def texture_slant_interaction(pairs, dataset, support):
    groups, pixels = contrast_support(dataset, support)
    result = dict(pixels=pixels, scenes=sum(map(len, groups.values())), captures=len(groups))
    if not groups:
        return result
    # Each scene contributes the same four cells. Using a different scene set
    # for each cell would mix the disparity geometry with scene composition.
    def scene_delta(iso, routed, name):
        a, b = [run["datasets"][dataset]["scenes"][name]["cells"] for run in (iso, routed)]
        gains = [(a[cell]["absolute_error"] - b[cell]["absolute_error"]) / a[cell]["n"] for cell in CONTRAST]
        return np.asarray((gains[0] - gains[1], gains[2] - gains[3]))

    strata = np.asarray([[np.mean([scene_delta(iso, routed, name) for name in names], axis=0)
                          for names in groups.values()] for iso, routed in pairs])
    matrix = strata[..., 0] - strata[..., 1]
    n = len(groups)
    rng = np.random.default_rng(743)
    index = rng.integers(n, size=(10000, n))
    boot = matrix.mean(axis=0)[index].mean(axis=1)
    return dict(**result, steep_minus_flat_epe_gain_by_seed=dict(low=strata[..., 0].mean(axis=1).tolist(),
                                                                high=strata[..., 1].mean(axis=1).tolist()),
                low_minus_high_steep_vs_flat_epe_gain_by_seed=matrix.mean(axis=1).tolist(),
                capture_ci95_for_seed_mean=np.quantile(boot, (0.025, 0.975)).tolist() if n >= 2 else None,
                capture_deltas=dict(zip(groups, matrix.T.tolist(), strict=True)))


def read_support(info):
    return {name: dict(**{key: row[key]["n"] for key in SCOPES},
                       cells={key: score["n"] for key, score in row["cells"].items()})
            for name, row in info["scenes"].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--support-only", action="store_true")
    args = parser.parse_args()
    pairs = []
    for seed in range(0 if args.support_only else 3):
        suffix = "" if seed == 0 else f"_seed{seed}"
        pair = [json.loads((args.folder / f"{name}_s20000_C64{suffix}.json").read_text())
                for name in ("iso", "routed")]
        if [p["mixer"] for p in pair] != ["iso", "routed"] or any(
                p["step"] != 20_000 or p["width"] != 64 for p in pair):
            raise ValueError(f"Unexpected checkpoints for seed {seed}")
        pairs.append(pair)
    result = {}
    published = args.folder / "support.json"
    audit = json.loads(published.read_text(encoding="utf-8")) if published.is_file() or args.support_only else None
    for dataset, expected_scenes in (("eth3d", 27), ("middlebury_quarter", 15)):
        if args.support_only:
            support = audit[dataset]["scenes"]
            if len(support) != expected_scenes:
                raise ValueError(f"Unexpected number of scenes in {dataset}")
            groups, pixels = contrast_support(dataset, support)
            result[dataset] = dict(scenes=len(support), captures=len({capture(dataset, x) for x in support}),
                                   paired_contrast=dict(captures=groups, pixels=pixels),
                                   texture_terciles=audit[dataset]["texture_terciles"],
                                   pixels={scope: sum(x[scope] for x in support.values()) for scope in SCOPES})
            continue
        info = pairs[0][0]["datasets"][dataset]
        if len(info["scenes"]) != expected_scenes:
            raise ValueError(f"Unexpected number of scenes in {dataset}")
        cells = sorted(next(iter(info["scenes"].values()))["cells"])
        support = read_support(info)
        if audit is not None and audit[dataset] != dict(scenes=support, texture_terciles=info["texture_terciles"]):
            raise ValueError(f"Evaluation support differs from pre-inference audit in {dataset}")
        for p in (item for pair in pairs for item in pair):
            other = p["datasets"][dataset]
            for field in ("bad_threshold_eval_px", "texture_terciles"):
                if info[field] != other[field]:
                    raise ValueError(f"Mixed {field} in {dataset}")
        result[dataset] = dict(bad_threshold_eval_px=info["bad_threshold_eval_px"],
                               groups={name: summarize(pairs, dataset, name) for name in (*SCOPES, *cells)},
                               texture_slant_interaction=texture_slant_interaction(pairs, dataset, support))
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.out)


if __name__ == "__main__":
    main()
