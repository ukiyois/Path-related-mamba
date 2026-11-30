"""Small CPU regression checks. Does not load datasets or start experiment runs.

  python -B explore3d/check_refactor.py
"""
import random
from importlib.util import find_spec
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "explore3d")]

import numpy as np
import torch
from torch import nn

from experiment import (adamw, atomic_save, capture_rng, load_checkpoint, load_model_state,
                        prepare_run, restore_rng, resume_checkpoint, save_checkpoint)
from ssm_utils import decay_groups, rms_normalize

HAS_LOCAL_SCANS = find_spec("irrot_v3") is not None and find_spec("irrot3d_v3") is not None
if HAS_LOCAL_SCANS:
    from irrot_v3 import Irrot2DSSMV3, Irrot2DVisionV3
    from irrot3d_v3 import Roesser3DMixer
else:
    Irrot2DSSMV3 = Irrot2DVisionV3 = Roesser3DMixer = None


class RefactorChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)

    def test_rms_large_half_and_double_gradient(self):
        x = torch.full((1, 4, 2, 2), 300., dtype=torch.float16, requires_grad=True)
        y = rms_normalize(x, 1)
        torch.testing.assert_close(y, torch.ones_like(y))
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        z = torch.randn(1, 2, 2, 2, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a: rms_normalize(a, 1), (z,)))

    @unittest.skipUnless(HAS_LOCAL_SCANS, "requires the unreleased local scan modules")
    def test_single_residual_default_forwarding(self):
        net = Irrot2DVisionV3(stages_dims=(4, 8), stages_depths=(1, 1), stages_heads=(1, 1),
                              img_size=8, n_classes=3, block_style="single_residual", use_gabor=False)
        output = net(torch.randn(1, 3, 8, 8))
        self.assertEqual(tuple(output.shape), (1, 3))
        output.square().mean().backward()

    @unittest.skipUnless(HAS_LOCAL_SCANS, "requires the unreleased local scan modules")
    def test_standard_readout_coverage_and_delta(self):
        net = Irrot2DSSMV3(2, d_state=2, n_heads=1, use_gabor=False,
                           readout="roesser_standard", coverage_mode="factorized")
        x = torch.randn(1, 2, 3, 3)
        forward, delta = net(x, return_delta=True)
        torch.testing.assert_close(delta, torch.zeros_like(delta))
        forward.square().sum().backward()
        self.assertIsNotNone(net.coverage_scale.grad)
        self.assertGreater(abs(net.coverage_scale.grad.item()), 0.)
        with torch.no_grad():
            net.coverage_scale.fill_(0.4)
        reverse, delta = net(x, return_delta=True)
        self.assertGreater(delta.abs().max().item(), 0.)
        self.assertGreater((reverse - forward).abs().max().item(), 0.)
        torch.testing.assert_close(reverse, net(x))

    @unittest.skipUnless(HAS_LOCAL_SCANS, "requires the unreleased local scan modules")
    def test_axis_baseline_has_no_single_layer_turn(self):
        u = torch.zeros(1, 5, 5, 1, 1)
        u[0, 2, 2] = 1
        core = Irrot2DSSMV3(1, d_state=1, n_heads=1, use_gabor=False, variant="sum4")
        h, v = core._sum4(u, torch.full_like(u, 0.5))
        self.assertEqual((h + v)[0, 3, 3].item(), 0.)
        self.assertGreater(h[0, 2, 4].item(), 0.)
        u = torch.zeros(1, 5, 5, 5, 1, 1)
        u[0, 2, 2, 2] = 1
        s = Roesser3DMixer._axis_sum(u, torch.full_like(u, 0.5))
        self.assertEqual(s[0, 3, 3, 2].item(), 0.)
        self.assertGreater(s[0, 2, 2, 4].item(), 0.)

    @unittest.skipUnless(HAS_LOCAL_SCANS, "requires the unreleased local scan modules")
    def test_composition_audit_matches_confined_solver(self):
        from theory.audit_composition import closure, witness
        from irrot_v3 import _exact_wavefront, _exact_wavefront_reverse
        rng = np.random.default_rng(7)
        for _ in range(5):
            free = rng.random((1, 3, 4)) > .35
            free[0, 1, 1] = True
            source = np.zeros_like(free)
            source[0, 1, 1] = True
            mask = torch.from_numpy(free)[..., None, None]
            u = torch.from_numpy(source).float()[..., None, None]
            a = .5 * mask
            for name, coupling in (("legacy_b0", 0.), ("legacy_pair", .2)):
                b = coupling * mask
                h, v = _exact_wavefront(u, a, b)
                forward = (h + v) * mask
                h, v = _exact_wavefront_reverse(forward, a, b)
                output = u + forward + (h + v) * mask
                expected = closure(source, free, name)
                np.testing.assert_array_equal(output[..., 0, 0].numpy() > 0, expected)
        evidence = witness()
        self.assertEqual(evidence["composed"], .25)
        self.assertEqual(evidence["zero_wall_gate_unmasked_intermediate"], 1.)

    @unittest.skipUnless(HAS_LOCAL_SCANS, "requires the unreleased local scan modules")
    def test_head_orthants_do_not_mutate_global_solver(self):
        import irrot_v3
        solver = irrot_v3._exact_wavefront
        flips = ((), (1,))
        net = Irrot2DSSMV3(2, d_state=1, n_heads=2, use_gabor=False, head_flips=flips)
        u = torch.randn(1, 3, 4, 2, 1, requires_grad=True)
        a, b = torch.full_like(u, .4), torch.full_like(u, .1)
        for reverse in (False, True):
            got = net._solve(u, a, b, reverse)
            solve = irrot_v3._exact_wavefront_reverse if reverse else solver
            expected = [[], []]
            for k, axes in enumerate(flips):
                values = [z[..., k:k + 1, :].flip(axes) if axes else z[..., k:k + 1, :]
                          for z in (u, a, b)]
                for j, value in enumerate(solve(*values)):
                    expected[j].append(value.flip(axes) if axes else value)
            for value, pieces in zip(got, expected):
                torch.testing.assert_close(value, torch.cat(pieces, -2))
            got[0].sum().backward(retain_graph=True)
        self.assertIs(irrot_v3._exact_wavefront, solver)
        self.assertTrue(torch.isfinite(u.grad).all())

    @unittest.skipUnless(HAS_LOCAL_SCANS, "requires the unreleased local scan modules")
    def test_factory_shapes_gradients_and_no_gabor(self):
        from mixers2d import make_mixer
        from vessel3d import VesselNet
        for kind in ("roesser", "roesser_g2", "roesser_b0", "roesser_o2", "conv"):
            with self.subTest(kind=kind):
                net = make_mixer(kind, 4, 8)
                self.assertFalse(any("gabor" in name for name, _ in net.named_parameters()))
                x = torch.randn(1, 4, 4, 4, requires_grad=True)
                y = net(x)
                self.assertEqual(y.shape, x.shape)
                y.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
        for kind in ("routed", "iso", "iso_ab", "b0", "conv"):
            with self.subTest(kind=kind):
                net = VesselNet(kind, 4, 1)
                self.assertFalse(any("gabor" in name for name, _ in net.named_parameters()))
                x = torch.randn(1, 1, 8, 8, 8, requires_grad=True)
                y = net(x)
                self.assertEqual(tuple(y.shape[-3:]), (8, 8, 8))
                y.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())

    @unittest.skipUnless(HAS_LOCAL_SCANS, "requires the unreleased local scan modules")
    def test_decay_partition_is_semantic_and_complete(self):
        net = Irrot2DSSMV3(2, d_state=2, n_heads=1, use_gabor=False, local_dw_kernel=3,
                           coverage_mode="factorized")
        net.input_to_state.weight._no_weight_decay = True
        groups = decay_groups(net, .01)
        decayed = {id(p) for p in groups[0]["params"]}
        exempt = {id(p) for p in groups[1]["params"]}
        self.assertFalse(decayed & exempt)
        self.assertEqual(decayed | exempt, {id(p) for p in net.parameters() if p.requires_grad})
        self.assertIn(id(net.local_dw.weight), decayed)
        self.assertIn(id(net.out_proj.weight), decayed)
        for value in (net.dt_log, net.A_self_log, net.A_cross_log, net.coverage_scale,
                      net.out_proj.bias, net.inner_norm.weight, net.input_to_state.weight):
            self.assertIn(id(value), exempt)

    def test_atomic_save_failure_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            atomic_save({"value": 3}, path)
            before = path.read_bytes()

            def fail(value, stream):
                stream.write(b"partial")
                raise OSError("simulated interrupted save")

            with patch("experiment.torch.save", side_effect=fail):
                with self.assertRaises(OSError):
                    atomic_save({"value": 4}, path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_rng_and_optimizer_resume_exactly(self):
        args = {"steps": 8, "seed": 9}
        rng = np.random.default_rng(9)
        saved = capture_rng(rng)
        expected = (random.random(), np.random.random(), rng.random(), torch.rand(3))
        rng = restore_rng(saved)
        got = (random.random(), np.random.random(), rng.random(), torch.rand(3))
        self.assertEqual(expected[:3], got[:3])
        torch.testing.assert_close(expected[3], got[3], rtol=0, atol=0)
        net = nn.Sequential(nn.Linear(2, 3), nn.GELU(), nn.Linear(3, 1))
        opt = adamw(net, 1e-3, .01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=8)

        def step(model, optimizer, scheduler, generator):
            x = torch.randn(2, 2) * float(generator.uniform(.8, 1.2))
            optimizer.zero_grad(set_to_none=True)
            model(x).square().mean().backward()
            optimizer.step()
            scheduler.step()

        step(net, opt, sched, rng)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "toy.pt"
            save_checkpoint(path, net, opt, sched, it=1, rng=rng, args=args)
            step(net, opt, sched, rng)
            resumed = nn.Sequential(nn.Linear(2, 3), nn.GELU(), nn.Linear(3, 1))
            opt2 = adamw(resumed, 1e-3, .01)
            sched2 = torch.optim.lr_scheduler.OneCycleLR(opt2, 1e-3, total_steps=8)
            it, rng2, _ = resume_checkpoint(path, resumed, opt2, sched2, args)
            self.assertEqual(it, 1)
            step(resumed, opt2, sched2, rng2)
            for a, b in zip(net.parameters(), resumed.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(opt.param_groups[0]["lr"], opt2.param_groups[0]["lr"])
            prepare_run(directory, "toy", args)
            with self.assertRaises(ValueError):
                prepare_run(directory, "toy", {**args, "seed": 10})
            self.assertEqual(load_checkpoint(path)["it"], 1)

    def test_historical_conv_and_wrapped_parameter_paths(self):
        from mixers2d import ConvMix
        net = nn.Module()
        net.body = nn.Sequential(nn.Module())
        net.body[0].mix = ConvMix(2)
        state = {k.replace("body.", "body.seq.").replace(".dw.", ".0.").replace(".pw.", ".2."): v.clone()
                 for k, v in net.state_dict().items()}
        load_model_state(net, state)

    def test_prefetched_batches_resume_at_consumed_position(self):
        from sceneflow import TrainingBatches
        all_batches = list(TrainingBatches(13, 3, 11, 7))
        for start in (1, 4, 5, 10, 11):
            self.assertEqual(list(TrainingBatches(13, 3, 11, 7, start)), all_batches[start:])
        self.assertEqual(len({item[1] for batch in all_batches for item in batch}), 33)
        with self.assertRaises(ValueError):
            TrainingBatches(2, 3, 1, 7)

    def test_sliding_windows_padding_overlap_batch_and_mode(self):
        from sliding import predict_windows
        for shape, conv in (((3, 7), nn.Conv2d), ((3, 5, 7), nn.Conv3d)):
            for channels in (1, 2):
                with self.subTest(shape=shape, channels=channels):
                    net = conv(1, channels, 1).train()
                    image = np.random.default_rng(3).normal(size=(1, *shape)).astype(np.float32)
                    expected = net(torch.from_numpy(image)[None]).sigmoid()[0].detach().numpy()
                    if channels == 1:
                        expected = expected[0]
                    for batch in (1, 3):
                        got = predict_windows(net, image, 4, "cpu", channels, batch)
                        np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-7)
                        self.assertTrue(net.training)
                    net.eval()
                    predict_windows(net, image, 4, "cpu", channels)
                    self.assertFalse(net.training)

    @unittest.skipUnless((ROOT / "explore3d" / "rivers.py").is_file(), "requires the local river prototype")
    def test_upstream_river_geometry_and_root_input(self):
        from data.prep_rivers import upstream_distance, upstream_turns
        from rivers import load
        root, a, b, c = (3, 1), (2, 1), (2, 2), (1, 2)
        kids = {root: [a], a: [b], b: [c]}
        distance = upstream_distance(kids, root, 5)
        turns = upstream_turns(kids, root, 5)
        self.assertEqual([int(distance[p]) for p in (root, a, b, c)], [3, 2, 1, 0])
        self.assertEqual([int(turns[p]) for p in (root, a, b, c)], [2, 1, 0, 0])
        with tempfile.TemporaryDirectory() as directory:
            masks = np.zeros((10, 5, 5), bool)
            masks[:, 3, 1] = True
            np.savez(Path(directory) / "test.npz", mask=masks, order=masks.astype(np.int8),
                     turns=np.broadcast_to(turns, masks.shape), dist=np.broadcast_to(distance, masks.shape),
                     outlet=np.tile(root, (10, 1)), tree_verified=True, geometry="upstream")
            splits = load(directory, ["test"])
            self.assertEqual([len(split[0]) for split in splits], [8, 1, 1])
            for split in splits:
                self.assertTrue(split[4][:, 3, 1].all())
                self.assertEqual(int(split[4].sum()), len(split[0]))

    @unittest.skipUnless((ROOT / "explore3d" / "data" / "prep_rivers.py").is_file(),
                         "requires the local river prototype")
    def test_river_raster_preserves_declared_connections(self):
        from data import prep_rivers

        def row(rid, downstream, order, coords):
            return SimpleNamespace(HYRIV_ID=rid, NEXT_DOWN=downstream, ORD_STRA=order,
                                   geometry=SimpleNamespace(geom_type="LineString", coords=coords))

        rows = [row(1, 0, 2, [(3, 3), (3, 0)]),
                row(2, 1, 1, [(0, 3), (3, 3)]),
                row(3, 1, 1, [(6, 3), (3, 3)])]
        sub = SimpleNamespace(total_bounds=(0, 0, 6, 6), iterrows=lambda: enumerate(rows))
        with patch.object(prep_rivers, "MIN_CELLS", 1), patch.object(prep_rivers, "MAX_FILL", 1.):
            good = prep_rivers.draw_tree(sub, 1, 11)
            self.assertIsNotNone(good)
            self.assertEqual(int(good[1][good[2]]), 2)
            rows[2].NEXT_DOWN = 2  # its geometry still joins reach 1, which is now the wrong downstream reach
            self.assertIsNone(prep_rivers.draw_tree(sub, 1, 11))

    @unittest.skipUnless((ROOT / "explore3d" / "flying_planes.py").is_file(),
                         "requires the unreleased local stereo module")
    def test_groupwise_correlation_short_width_and_gradient(self):
        from flying_planes import gwc_volume
        left = torch.randn(1, 4, 2, 3, requires_grad=True)
        right = torch.randn_like(left, requires_grad=True)
        volume = gwc_volume(left, right, 5, 2)
        self.assertEqual(tuple(volume.shape), (1, 2, 5, 2, 3))
        torch.testing.assert_close(volume[:, :, 3:], torch.zeros_like(volume[:, :, 3:]))
        torch.testing.assert_close(volume[:, :, 0], (left * right).reshape(1, 2, 2, 2, 3).mean(2))
        volume.sum().backward()
        self.assertTrue(torch.isfinite(left.grad).all() and torch.isfinite(right.grad).all())


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
