"""HVM hepatic portal and hepatic veins on contrast-enhanced CT (Hepatic Vessel Map, Zenodo record 17863696, CC BY 4.0:
two centres, portal-vein and hepatic-vein masks to third-order branches) -> isotropic 1.6 mm volumes cropped around
the vessels (npz: img float16 in [0, 1] (window -100..400 HU), pv and hv uint8), and a fixed 80 / 20 train / test
split, as prep_hipas.py does for HiPaS.

The images of a centre are numbered differently from its masks, so a mask pair (portal k, hepatic k) is matched to the
one image of the same centre with the same NIfTI geometry: shape, voxel size and origin (to 0.1 mm). This pairs 106
of 106 cases in Center 1 and 174 of 176 in Center 2 (one mask geometry fits two images, one fits none; both left
out). Volumes are brought to the closest canonical (RAS) orientation before resampling. The log gives the mean
intensity inside each tree, a check that the masks sit on enhanced vessels.

  python explore3d/data/prep_hvm.py "/data/datasets/hvm/raw/HVM_Dataset.zip" /data/datasets/hvm
"""
import gzip
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

SPACING = 1.6               # mm, isotropic (as HiPaS)
HU = (-100.0, 400.0)        # contrast-enhanced vessels and liver
TOP = "HVM Dataset"


def geometry(z, member):
    """(shape, voxel size, origin) from the header alone."""
    with z.open(member) as f, gzip.GzipFile(fileobj=f) as g:
        h = nib.Nifti1Header.from_fileobj(g)
    return (tuple(int(s) for s in h.get_data_shape()[:3]), tuple(np.round(h.get_zooms()[:3], 3).tolist()),
            tuple(np.round(h.get_best_affine()[:3, 3], 1).tolist()))


def read(zpath, member):
    with zipfile.ZipFile(zpath) as z:
        img = nib.Nifti1Image.from_bytes(gzip.decompress(z.read(member)))
    img = nib.as_closest_canonical(img)
    return np.asanyarray(img.dataobj), np.asarray(img.header.get_zooms()[:3], np.float64)


def one(args):
    case, zpath, m_img, m_pv, m_hv, out = args
    from scipy import ndimage
    ct, sp = read(zpath, m_img)
    pv, _ = read(zpath, m_pv)
    hv, _ = read(zpath, m_hv)
    if ct.shape != pv.shape or ct.shape != hv.shape:
        return case, None, f"shape {ct.shape} {pv.shape} {hv.shape}"
    hu_pv, hu_hv = float(ct[pv > 0].mean()), float(ct[hv > 0].mean())
    zoom = sp / SPACING
    img = ndimage.zoom(np.clip(ct.astype(np.float32), *HU), zoom, order=1)
    pvr = ndimage.zoom((pv > 0).astype(np.float32), zoom, order=1) > 0.5
    hvr = ndimage.zoom((hv > 0).astype(np.float32), zoom, order=1) > 0.5
    both = pvr & hvr
    pvr &= ~both
    hvr &= ~both
    nz = np.argwhere(ndimage.binary_dilation(pvr | hvr, iterations=8))
    if len(nz) == 0:
        return case, None, "empty masks"
    lo, hi = nz.min(0), nz.max(0) + 1
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    img = ((img[sl] - HU[0]) / (HU[1] - HU[0])).astype(np.float16)
    np.savez_compressed(out / f"{case}.npz", img=img, pv=pvr[sl].astype(np.uint8), hv=hvr[sl].astype(np.uint8))
    return case, img.shape, (f"spacing {np.round(sp, 2).tolist()} pv {int(pvr.sum())} hv {int(hvr.sum())} "
                             f"overlap {int(both.sum())} HU pv {hu_pv:.0f} hv {hu_hv:.0f}")


if __name__ == "__main__":
    zpath, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.endswith(".nii.gz")]
    jobs = []
    with zipfile.ZipFile(zpath) as z:
        for c in (1, 2):
            def pick(folder):
                pre = f"{TOP}/Center {c}/{folder}/"
                return {int(Path(n).name.split(".")[0]): n for n in names if n.startswith(pre)}
            img, pv, hv = pick("Image"), pick("Annotation_Portal veins"), pick("Annotation_Hepatic veins")
            by_geo = {}
            for k, m in img.items():
                by_geo.setdefault(geometry(z, m), []).append(m)
            for k in sorted(set(pv) & set(hv)):
                g = geometry(z, pv[k])
                match = by_geo.get(g, [])
                if len(match) != 1 or geometry(z, hv[k]) != g:
                    print(f"c{c}_{k:03d} left out: {len(match)} images with its geometry", flush=True)
                    continue
                jobs.append((f"c{c}_{k:03d}", zpath, match[0], pv[k], hv[k], out))
    kept = []
    with ProcessPoolExecutor(32) as ex:
        for case, shape, info in ex.map(one, jobs):
            print(case, shape, info, flush=True)
            if shape is not None:
                kept.append(case)
    kept.sort()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(kept))
    ntr = int(round(0.8 * len(kept)))
    split = dict(train=sorted(kept[i] for i in perm[:ntr]), test=sorted(kept[i] for i in perm[ntr:]))
    (out / "split.json").write_text(json.dumps(split, indent=1))
    print(len(split["train"]), "train /", len(split["test"]), "test")
