"""Catchment delineation on HydroSHEDS: tiles of the raw DEM with outlets on rivers, for explore3d/catchment.py.

Source: HydroSHEDS v1 (Lehner, Verdin & Jarvis 2008; hydrosheds.org), 15 arc-second rasters, free to download without
registration: the void-filled DEM (hyd_<region>_dem_15s.tif), which is the input, and the flow directions
(hyd_<region>_dir_15s.tif, D8), which define the target. The flow directions come from the hydrologically
conditioned 3 arc-second DEM (stream burning, corrections), so they are not a function of the input DEM: pit filling
and steepest descent on the same raw DEM recover the official catchment with a median IoU of 0.73-0.82 depending on
the continent (explore3d/data/check_catchment.py).

Tiles: n x n windows on a fixed grid, kept when every cell has a flow direction (no sea, no lake mask), almost no
sinks and some relief. Outlets: up to K cells per tile whose in-tile catchment has at least min_area cells, drawn
log-uniformly in catchment size. An outlet is kept only when its catchment inside the tile is the same with a margin
of m cells around the tile, so no water leaves the tile and comes back to the outlet unseen. Split 80 / 10 / 10 by
blocks of 8 x 8 tiles, so neighbouring tiles fall in the same split.

Stored per region: dem (T, n, n) int16, dirk (T, n, n) int8 (D8 index 0-7 = E, SE, S, SW, W, NW, N, NE, y down; -1 for
a sink), outlets (T, K) int32 (flat index, -1 = none), origin (T, 2) int32 (row, column in the raster), split (T,)
int8 (0 train, 1 val, 2 test). report.json holds counts and the classical reference on the test outlets.

  python explore3d/data/prep_catchment.py --root /data/datasets/hydrosheds --out /data/datasets/catchment
"""
from __future__ import annotations

import argparse
import json
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import tifffile

from check_catchment import CODE2K, accumulate, catchment, down_of, fill_d8, kids_csr, snap

REGIONS = ["eu", "af", "as", "na", "sa", "au"]


def build_region(job):
    region, root, n, K, min_area, m = job
    dem = tifffile.imread(f"{root}/hyd_{region}_dem_15s.tif")
    dr = tifffile.imread(f"{root}/hyd_{region}_dir_15s.tif")
    dk_full = CODE2K[dr]
    H, W = dr.shape
    rng = np.random.default_rng(zlib.crc32(region.encode()))
    out = dict(dem=[], dirk=[], outlets=[], origin=[], split=[])
    classical, areas = [], []
    for y in range(m, H - n - m + 1, n):
        for x in range(m, W - n - m + 1, n):
            d = dr[y:y + n, x:x + n]
            if (d == 255).any() or (d == 0).mean() > 0.002:
                continue
            z = dem[y:y + n, x:x + n]
            if (z > 30000).any() or z.std() < 1:
                continue
            dk = dk_full[y:y + n, x:x + n]
            down = down_of(dk)
            start, idx = kids_csr(down)
            acc = accumulate(down)
            cand = np.flatnonzero(acc >= min_area)
            if len(cand) == 0:
                continue
            downp = down_of(dk_full[y - m:y + n + m, x - m:x + n + m])
            sp, ip = kids_csr(downp)
            npad = n + 2 * m
            inner = np.zeros((npad, npad), bool)
            inner[m:m + n, m:m + n] = True
            w = 1.0 / acc[cand]
            order = rng.choice(cand, size=len(cand), replace=False, p=w / w.sum())
            keep = []
            for p in order:
                if len(keep) == K:
                    break
                mem = catchment(start, idx, p, n * n)
                py, px = divmod(int(p), n)
                memp = catchment(sp, ip, (py + m) * npad + px + m, npad * npad).reshape(npad, npad)
                if memp[~inner].any() or memp[inner].sum() != mem.sum():
                    continue                                   # water leaves the tile and returns: drop
                keep.append(int(p))
                areas.append(int(mem.sum()))
            if not keep:
                continue
            block = zlib.crc32(f"{region}/{y // (8 * n)}/{x // (8 * n)}".encode()) / 2 ** 32
            split = 0 if block < 0.8 else (1 if block < 0.9 else 2)
            if split == 2:                                     # classical reference on the test outlets
                cdown = fill_d8(z.astype(np.float64))
                cs, ci = kids_csr(cdown)
                cacc = accumulate(cdown)
                for p in keep:
                    mem = catchment(start, idx, p, n * n)
                    cm = catchment(cs, ci, snap(cacc, p, n), n * n)
                    classical.append(float((mem & cm).sum() / (mem | cm).sum()))
            out["dem"].append(z.astype(np.int16))
            out["dirk"].append(dk.astype(np.int8))
            out["outlets"].append(keep + [-1] * (K - len(keep)))
            out["origin"].append((y, x))
            out["split"].append(split)
    arrays = dict(dem=np.stack(out["dem"]), dirk=np.stack(out["dirk"]), outlets=np.array(out["outlets"], np.int32),
                  origin=np.array(out["origin"], np.int32), split=np.array(out["split"], np.int8))
    sp = arrays["split"]
    rep = dict(tiles=int(len(sp)), train=int((sp == 0).sum()), val=int((sp == 1).sum()), test=int((sp == 2).sum()),
               outlets=int((arrays["outlets"] >= 0).sum()), area_median=float(np.median(areas)),
               area_p90=float(np.percentile(areas, 90)), classical_test_iou_mean=float(np.mean(classical)),
               classical_test_iou_median=float(np.median(classical)), classical_test_outlets=len(classical))
    return region, arrays, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/datasets/hydrosheds")
    ap.add_argument("--out", default="/data/datasets/catchment")
    ap.add_argument("--regions", default=",".join(REGIONS))
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--outlets", type=int, default=8)
    ap.add_argument("--min_area", type=int, default=200)
    ap.add_argument("--margin", type=int, default=64)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    regions = args.regions.split(",")
    jobs = [(r, args.root, args.n, args.outlets, args.min_area, args.margin) for r in regions]
    report = {}
    with Pool(len(jobs)) as pool:
        for region, arrays, rep in pool.imap_unordered(build_region, jobs):
            np.savez(out / f"{region}.npz", **arrays)
            report[region] = rep
            print(region, json.dumps(rep), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
