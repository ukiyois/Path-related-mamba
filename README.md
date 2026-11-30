# Path-related-mamba

Experiments on how far information can travel through multi-dimensional state-space-model (SSM) scans: how many layers
an axis-aligned, orthant or serialized scan needs to carry a signal along a path with a given number of turns, and
what changes when the scan is coupled, covers more orthants, or routes its coupling in 3-D.

## Layout

- `explore3d/`: experiment drivers and evaluation.
  - synthetic: `corridor.py` (2-D corridors with exactly K turns, orientation and flip-augmentation controls);
  - synthetic long-range task: `pathfinder.py` with the generator `data/gen_pathfinder.py`;
  - real data where the signal has to follow a structure: `citymap.py` (shortest paths on real city maps, the CSM
    benchmark of Neural A*), `flowtrace.py` (downstream flow tracing on HydroSHEDS DEMs; `flowtrace_specific.py`
    scores source-specific recall), `pulmav.py` (pulmonary artery / vein separation on non-contrast CT, HiPaS, and
    portal / hepatic vein separation on liver CT, HVM via `data/prep_hvm.py`), `retina_av.py` (retinal artery / vein
    classification), `sceneflow.py` (stereo cost aggregation) with zero-shot evaluation on real scenes
    (`real_stereo.py`, `kitti_zeroshot.py`, `stereo_bins.py`);
  - scope: `thin2d.py`, `vessel3d.py` (ordinary thin-structure segmentation), `catchment.py` (catchment delineation);
  - analysis: `depend_citymap.py`, `depend_pulmav.py`, `depend_catchment.py` (input-gradient dependence of trained
    networks), `vessel_pieces.py` (pieces of real vessel paths per path family), `bench_fix.py` (cost of the remedies);
  - theory checks on the CPU: `theory/` (window-attention reach, capacity across a cut, reach of each path family on
    the city maps with and without the depthwise convolution before the scan);
  - published mixers wrapped from their official code: `zoo2d_ext.py`, `zoo2d.py`;
  - data preparation: `explore3d/data/`; result tables: `explore3d/summ_*.py`.
- `third_party/`: `baselines.txt` pins the official repositories; `fetch_baselines.sh` clones them;
  `build_2dmamba.sh` builds the 2DMamba kernel with the fixes in `patches/2DMamba.patch` (checked by
  `explore3d/check_v2dmamba.py`).

Some mixers and kernels used in the experiments are not released yet; the drivers that need them stop with an
import error until they are.

## Data

Nothing is stored in the repository. The preparation scripts document the sources: Neural A* planning-datasets
(CSM), HydroSHEDS (15 arc-second DEM and flow directions), HiPaS (Zenodo 14879605), HVM, the multi-disease fundus
segmentation dataset (figshare 32646378), MSD Task08, DeepCrack, Massachusetts Roads, SceneFlow, ETH3D, Middlebury,
KITTI 2012 / 2015.
