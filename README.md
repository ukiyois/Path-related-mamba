# Path-related-mamba

Experiments on how far information can travel through multi-dimensional state-space-model (SSM) scans: how many layers
an axis-aligned, orthant or serialized scan needs to carry a signal along a path with a given number of turns, and
what changes when the scan is coupled, covers more orthants, or routes its coupling in 3-D.

Current progress and the plan for the next steps, for collaborators (in Chinese):
[docs/research_status.md](docs/research_status.md).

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
  - theory checks on the CPU: `theory/` (complete selective value/tangent propagation, real-weighted analytic
    profiles, exact junction geometry and depth/permeability
    frontiers and exact finite-image seeds, anisotropic kernels, interleaved scale-state profiles and prefix certificates, all-path/dense-query
    routing, fixed fresh-injection ports, finite softmax, normalized source recovery, task-risk decompositions for
    actual head inputs, sharp information/accuracy conversion, posterior control codes, finite order/MST precision,
    exact decoding budgets and metric regression/log-loss/margin
    frontiers, plus historical city-map support audits);
  - published mixers wrapped from their official code: `zoo2d_ext.py`, `zoo2d.py`;
  - data preparation: `explore3d/data/`; result tables: `explore3d/summ_*.py`.
- `third_party/`: `baselines.txt` pins the official repositories; `fetch_baselines.sh` clones them;
  `build_2dmamba.sh` builds the 2DMamba kernel with the fixes in `patches/2DMamba.patch` (checked by
  `explore3d/check_v2dmamba.py`).

Some mixers and kernels used in the experiments are not released yet; the drivers that need them stop with an
import error until they are.

## Current code protocol

The learning-theory experiments share their residual blocks (`blocks.py`), mixer construction (`mixers2d.py`,
`mixers3d.py`), overlapping-window inference (`sliding.py`) and experiment state handling (`experiment.py`).
The current Roesser experiment variants use an ordinary zero-initialized 3x3 depthwise residual before state injection
(3x3x3 in 3-D). Gabor filters are disabled in these factories. Historical backbone options remain available only for
compatibility with archived models.

`roesser_b0` / `b0` now use four / six independent directional axis scans. The archived baseline disabled cross-axis
coupling but still composed a forward and reverse solve; that composition could turn within a block. Evaluation of
archived checkpoints explicitly selects `legacy=True` to preserve their original semantics and parameter layout.
Per-head orthants are now instance settings instead of temporary changes to a global solver.

New runs carry `protocol=2` and their configuration in checkpoints and result records. Use a separate output directory
for this protocol; the drivers reject incompatible existing outputs before training. Changes to filtering, the axis
control and weight-decay grouping change the experiment specification, so archived scores must retain their historical
protocol. They are not replaced by results from a code-only check.

Checkpoints are written atomically and include optimizer, scheduler and random-generator states for resumption.
SceneFlow seeds each sample by its consumed batch position, so worker prefetch does not change the resumed crop or
augmentation sequence. Pathfinder retains both the best-validation weights and a separate last-step resume checkpoint.
The ordinary segmentation drivers now save weights as well. Archived NumPy generator checkpoints and older convolution
parameter paths are supported by the shared loader.

The historical `b0` control and the new independent-axis control are different operators. Their current theoretical
mapping and the conditional six-run minimum for a new matched comparison are in
[the unified research record](docs/research_status.md); the [original audit](docs/b0_audit_20261130.md) preserves its
evidence. Standalone CPU checks need only NumPy:

```text
python -B explore3d/theory/audit_composition.py
python -B explore3d/theory/check_propagation_laws.py
```

Small CPU correctness checks, without data downloads or experiment training:

```text
python -B explore3d/check_refactor.py
```

Checks that require unreleased local scan modules or local task prototypes are skipped in the public checkout.
These checks cover scan geometry, gradients, numerical normalization, checkpoint safety and resumption, shared inference,
and the river root marker / upstream geometry. They do not establish training accuracy or GPU speed. River preparation
now requires a topology-verified cell tree and stores upstream dependency lengths and turns; old river data must be
regenerated explicitly before use with the corrected two-channel river driver.

## Data

Nothing is stored in the repository. The preparation scripts document the sources: Neural A* planning-datasets
(CSM), HydroSHEDS (15 arc-second DEM and flow directions), HiPaS (Zenodo 14879605), HVM, the multi-disease fundus
segmentation dataset (figshare 32646378), MSD Task08, DeepCrack, Massachusetts Roads, SceneFlow, ETH3D, Middlebury,
KITTI 2012 / 2015.
