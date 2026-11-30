"""Evaluate paired SceneFlow checkpoints on all labeled real stereo scenes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from stereo_bins import SLANT_NAMES, TEX_NAMES, build, slant_texture
from zeroshot import load_pair, predict


def scene_dirs(root):
    dirs = sorted(p.parent for p in root.rglob("disp0GT.pfm"))
    for path in dirs:
        missing = [name for name in ("im0.png", "im1.png", "mask0nocc.png") if not (path / name).is_file()]
        if missing:
            raise ValueError(f"{path} is missing {missing}")
    identifiers = [p.name for p in dirs]
    if not dirs or len(identifiers) != len(set(identifiers)):
        raise ValueError(f"Expected uniquely named labeled scenes in {root}")
    return dirs


def geometry(scenes, max_disp):
    rng = np.random.default_rng(0)
    samples = []
    for path in scenes:
        left, _, disparity, nocc = load_pair(path)
        slant, texture = slant_texture(left, disparity, max_disp)
        # Exclude unavailable neighbors and depth boundaries from the interior analysis.
        valid = nocc & torch.isfinite(disparity) & (disparity > 0) & (disparity <= max_disp - 4)
        interior = interior_mask(valid) & (slant < len(SLANT_NAMES) - 1)
        vals = texture[interior].numpy()
        if vals.size:
            samples.append(rng.choice(vals, min(20_000, vals.size), replace=False))
    if not samples:
        raise ValueError("There are no valid interior pixels for texture stratification")
    return torch.as_tensor(np.quantile(np.concatenate(samples), (1 / 3, 2 / 3)), dtype=torch.float32)


def interior_mask(valid):
    interior = torch.zeros_like(valid)
    interior[1:-1, 1:-1] = (valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1]
                             & valid[1:-1, :-2] & valid[1:-1, 2:])
    return interior


def scores(error, mask, threshold):
    errors = error[mask]
    return dict(n=errors.numel(), absolute_error=errors.double().sum().item(),
                bad=(errors > threshold).sum().item())


def scene_masks(left, disparity, nocc, cuts, max_disp):
    valid = nocc & torch.isfinite(disparity) & (disparity > 0)
    in_range = valid & (disparity < max_disp)
    # The soft argmin is over indices 0 through D-1 at stride four.
    representable = valid & (disparity <= max_disp - 4)
    slant, texture = slant_texture(left, disparity, max_disp)
    interior = interior_mask(representable)
    tex = torch.bucketize(texture, cuts)
    cells = {f"{s}|{t}": interior & (slant == i) & (tex == j)
             for i, s in enumerate(SLANT_NAMES[:-1]) for j, t in enumerate(TEX_NAMES)}
    return dict(all=valid, sceneflow_range=in_range, representable=representable), cells


def support(datasets, cuts, max_disp):
    output = {}
    for name, scenes in datasets.items():
        counts = {}
        for path in scenes:
            left, _, d, nocc = load_pair(path)
            scopes, cells = scene_masks(left, d, nocc, cuts[name], max_disp)
            counts[path.name] = dict(**{k: int(v.sum()) for k, v in scopes.items()},
                                    cells={k: int(v.sum()) for k, v in cells.items()})
        output[name] = dict(texture_terciles=cuts[name].tolist(), scenes=counts)
    return output


def evaluate(net, scenes, cuts, threshold, max_disp, dev):
    results = {}
    for path in scenes:
        left, right, disparity, nocc = load_pair(path)
        pred = predict(net, left, right, dev)
        if not torch.isfinite(pred).all():
            raise ValueError(f"Nonfinite disparity prediction in {path.name}")
        error = (pred - disparity).abs()
        scopes, cells = scene_masks(left, disparity, nocc, cuts, max_disp)
        results[path.name] = dict(**{k: scores(error, v, threshold) for k, v in scopes.items()},
                                  cells={k: scores(error, v, threshold) for k, v in cells.items()})
    return results


def save(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def existing_result(path, identity, datasets, cuts, thresholds):
    if not path.is_file():
        return False
    stored = json.loads(path.read_text(encoding="utf-8"))
    if any(stored[key] != value for key, value in identity.items()):
        raise ValueError(f"Previous result uses a different checkpoint or protocol: {path}")
    if set(stored["datasets"]) != set(datasets):
        raise ValueError(f"Previous result has incomplete datasets: {path}")
    for name, scenes in datasets.items():
        dataset = stored["datasets"][name]
        if (set(dataset["scenes"]) != {scene.name for scene in scenes}
                or dataset["texture_terciles"] != cuts[name].tolist()
                or dataset["bad_threshold_eval_px"] != thresholds[name]):
            raise ValueError(f"Previous result has different evaluation support: {path}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eth3d", type=Path, required=True)
    parser.add_argument("--middlebury-quarter", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--support-only", action="store_true", help="Count annotated pixels without model inference.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.support_only == bool(args.checkpoints):
        parser.error("Pass either --support-only or --checkpoints")
    roots = {"eth3d": args.eth3d, "middlebury_quarter": args.middlebury_quarter}
    # Score at input resolution. Middlebury's two full-resolution pixels
    # correspond to half a pixel at quarter resolution.
    thresholds = {"eth3d": 1.0, "middlebury_quarter": 0.5}
    datasets = {name: scene_dirs(root) for name, root in roots.items()}
    if tuple(map(len, datasets.values())) != (27, 15):
        raise ValueError(f"Expected ETH3D 27 and Middlebury 15 labeled scenes, got {list(map(len, datasets.values()))}")
    cuts = {name: geometry(scenes, 192) for name, scenes in datasets.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    if args.support_only:
        save(args.out / "support.json", support(datasets, cuts, 192))
        return
    if len({path.stem for path in args.checkpoints}) != len(args.checkpoints):
        raise ValueError("Checkpoint names must be unique")
    for path in args.checkpoints:
        net, step, mixer, width = build(path, args.device)
        if net.D * 4 != 192:
            raise ValueError(f"{path} does not use the 192-pixel evaluation disparity range")
        if step != 20_000:
            raise ValueError(f"Unexpected checkpoint: {path}, {step=}")
        identity = dict(checkpoint=path.stem, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        step=step, mixer=mixer, width=width, max_disp=192, representable_max=188)
        target = args.out / f"{path.stem}.json"
        if existing_result(target, identity, datasets, cuts, thresholds):
            print(path.stem, "already scored with matching checkpoint and evaluation support", flush=True)
            del net
            continue
        result = dict(identity, datasets={})
        for name, scenes in datasets.items():
            threshold = thresholds[name]
            result["datasets"][name] = dict(texture_terciles=cuts[name].tolist(),
                                            bad_threshold_eval_px=threshold,
                                            scenes=evaluate(net, scenes, cuts[name], threshold, 192, args.device))
            print(path.stem, name, len(scenes), "scored", flush=True)
        save(target, result)
        del net


if __name__ == "__main__":
    main()
