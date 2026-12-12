"""Small CPU regressions. Run python -m unittest rill.test_rill."""

import hashlib
import unittest
from collections import Counter

import numpy as np
import torch

from rill.datasets.facets import COUNTS, check_identity, cut_stone, recipe
from rill.datasets.flow_repair import correction, repair_copy
from rill.datasets.long_windows import positions
from rill.evaluate import quiet_pulses, trail_projection
from rill.model import Rill
from rill.studies.contrast import scores
from rill.studies.edge_profiles import shape
from rill.studies.glass import glass_metrics
from rill.studies.light_response import driven, memory_contrast, patches, signal
from rill.studies.line_audit import count
from rill.studies.mirror import prompt_response, residue
from rill.studies.pavement import summary, tiles
from rill.studies.phase import crop, moved
from rill.studies.regions import measure
from rill.studies.resolution import resolution
from rill.studies.rings import jitter
from rill.studies.strokes import perturb
from rill.surf import Surf, gather_surface, keyed_rgb, shifted_context
from rill.train import (
    CHANNELS,
    add_facet,
    add_recall,
    boundary_loss,
    denser_grid,
    line_loss,
    medium_loss,
    objectives,
    profile_loss,
    rollout,
    sparkle_loss,
    split_readout,
    transfer_context,
    views,
)
from rill.training.caustics import caustic
from rill.training.illumination import (
    chroma_stability,
    delayed_gain,
    pulse,
    track_stability,
)
from rill.training.materials import (
    bevel_pair,
    fluted_pair,
    layered_pair,
    material_pair,
    sparse_pair,
)


class RillTests(unittest.TestCase):
    def test_no_spatial_decimation(self):
        torch.manual_seed(127)
        kw = {
            "energy": True,
            "compact": True,
            "fast_context": True,
            "scale_side": 8,
            "recall": True,
            "dye": True,
        }
        net = Surf(**kw)
        count = sum(p.numel() for p in net.parameters())
        net.use_full_grid()
        self.assertEqual(count, sum(p.numel() for p in net.parameters()))
        seen = []
        for layer in net.modules():
            self.assertNotIsInstance(
                layer, (torch.nn.ConvTranspose2d, torch.nn.PixelShuffle)
            )
            if isinstance(layer, torch.nn.Conv2d):
                self.assertEqual(layer.stride, (1, 1))
                layer.register_forward_hook(lambda m, i, o: seen.append(o.shape[-2:]))
        for h, w in ((21, 31), (12, 24)):
            seen.clear()
            x = torch.rand(1, 3, 13, h, w)
            y = rollout(net, x)
            self.assertGreater(len(seen), 30)
            self.assertEqual(set(seen), {(h, w)})
            y.mean().backward()
            self.assertTrue(
                all(
                    p.grad is not None and p.grad.isfinite().all()
                    for p in net.parameters()
                )
            )
            other = Surf(**kw, full_grid=True)
            other.load_state_dict(net.state_dict())
            torch.testing.assert_close(y, rollout(other, x))

    def test_thin(self):
        from rill.thin import compress

        kw = {
            "energy": True,
            "compact": True,
            "fast_context": True,
            "scale_side": 8,
            "recall": True,
            "dye": True,
        }
        for mode, grid in (("flat", "full_grid"), ("outer", "native_outer")):
            base = Surf(**kw, **{grid: True})
            compress(base, mode)
            self.assertEqual(base.halfway[1][0].out_channels, 16)
            self.assertEqual(base.wide[1][0].out_channels, 16 if mode == "flat" else 64)
            other = Surf(**kw, **{grid: True}, thin=mode)
            other.load_state_dict(base.state_dict())
            for h, w in ((21, 31), (24, 32)):
                x = torch.rand(1, 3, 13, h, w)
                y = rollout(base, x)
                self.assertEqual(y.shape[-2:], (h, w))
                torch.testing.assert_close(y, rollout(other, x))
                y.mean().backward()
                self.assertTrue(
                    all(
                        p.grad is not None and p.grad.isfinite().all()
                        for p in base.parameters()
                    )
                )

    def test_luminous_ribbons(self):
        from rill.datasets.luminous import IDS, expanded
        from rill.training.ribbons import replace_slot

        split = expanded()
        self.assertEqual(len(split["train"]), 270)
        self.assertEqual(set(split["train"][-6:]), set(IDS))
        self.assertFalse(set(split["train"]) & set(split["validation"]))
        clips = torch.arange(37.0).expand(3, 8, 7, 9, 37)
        frames = torch.zeros(8, 5, 13, 4, 6)
        truth = torch.zeros(4, 5, 3, 4, 6)
        replace_slot(frames, truth, clips, np.random.default_rng(42), 1, 2, 3)
        self.assertTrue((truth[:3] == 0).all())
        self.assertEqual(float(truth[3, 0, 2, 1, 1]), 26)
        self.assertEqual(float(frames[3, 0, -1, 0, 0]), 36)
        self.assertNotEqual(float(frames[3, 0, 0, 0, 0]), float(frames[7, 0, 0, 0, 0]))
        torch.testing.assert_close(frames[3, :, 3:], frames[7, :, 3:])
        self.assertEqual(float(frames[[0, 1, 2, 4, 5, 6]].abs().sum()), 0.0)

    def test_motion_cues(self):
        from rill.velocity import encode

        x = (
            torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 80.0])
            .view(1, 1, 1, -1)
            .expand(1, 2, 7, -1)
        )
        f = encode(x, "relative")
        self.assertTrue((f.abs() <= 1).all())
        self.assertTrue((f[:, 0].diff() > 0).all())
        torch.testing.assert_close(f[:, 2:4, :, 1], f[:, 2:4, :, 3])
        torch.testing.assert_close(f[:, 4:6, :, 1], -f[:, 4:6, :, 3])
        torch.testing.assert_close(f[:, 2:6, :, 0], f[:, 2:6, :, 4])
        torch.testing.assert_close(f[:, 2:6], encode(x + 1.0, "phase")[:, 2:6])
        torch.testing.assert_close(
            f[:, 6:], encode(x + 1.0, "relative")[:, 6:], atol=2e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            encode(torch.ones_like(x) * 2.5, "relative")[:, 6:], torch.zeros_like(x)
        )
        flip = encode(-x, "relative")
        torch.testing.assert_close(flip[:, 2:4], f[:, 2:4])
        torch.testing.assert_close(flip[:, 4:], -f[:, 4:])

    def test_motion_injection(self):
        kw = {
            "energy": True,
            "compact": True,
            "fast_context": True,
            "scale_side": 8,
            "recall": True,
            "dye": True,
        }
        x = torch.rand(1, 3, 13, 16, 24)
        for mode in ("speed", "phase", "relative"):
            model = Surf(**kw)
            y = rollout(model, x)
            model.add_velocity(mode)
            new = rollout(model, x)
            torch.testing.assert_close(y, new)
            new.mean().backward()
            for layer in (model.stem, model.halfway[0][0]):
                self.assertEqual(layer.in_channels, 24)
                grad = layer.weight.grad[:, 16:]
                self.assertTrue(grad.isfinite().all() and grad.abs().max() > 0)
            reloaded = Surf(**kw, velocity=mode)
            reloaded.load_state_dict(model.state_dict())
            torch.testing.assert_close(rollout(reloaded, x), new)

    def test_transfer(self):
        from rill.training.distill import transfer_loss

        target = torch.rand(2, 5, 3, 13, 16)
        teacher = target.repeat(2, 1, 1, 1, 1).requires_grad_()
        self.assertAlmostEqual(
            float(transfer_loss(teacher.detach(), teacher, target)), 0.0
        )
        x = torch.rand_like(teacher, requires_grad=True)
        loss = transfer_loss(x, teacher, target)
        self.assertGreater(float(loss.detach()), 0.0)
        torch.testing.assert_close(loss, transfer_loss(x * 3, teacher * 3, target * 3))
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(x.grad.isfinite().all() and x.grad.abs().max() > 0)
        self.assertEqual(float(x.grad[:, :2].abs().max()), 0.0)

    def test_native_outer(self):
        kw = {
            "energy": True,
            "compact": True,
            "fast_context": True,
            "scale_side": 8,
            "recall": True,
            "dye": True,
        }
        net = Surf(**kw)
        count = sum(p.numel() for p in net.parameters())
        net.use_native_outer()
        self.assertEqual(count, sum(p.numel() for p in net.parameters()))
        grids = set()
        for m in net.modules():
            if isinstance(m, torch.nn.Conv2d):
                m.register_forward_hook(lambda m, i, o: grids.add(tuple(o.shape[-2:])))
        for h, w in ((21, 31), (24, 32)):
            x = torch.rand(1, 3, 13, h, w)
            y = rollout(net, x)
            self.assertEqual(grids, {(24, 32), (12, 16), (6, 8)})
            self.assertEqual(y.shape[-2:], (h, w))
            grids.clear()
            y.mean().backward()
            self.assertTrue(
                all(
                    p.grad is not None and p.grad.isfinite().all()
                    for p in net.parameters()
                )
            )
            other = Surf(**kw, native_outer=True)
            other.load_state_dict(net.state_dict())
            torch.testing.assert_close(y, rollout(other, x))

    def test_matched_capacity(self):
        torch.manual_seed(7)
        x = torch.rand(1, 4, 13, 16, 19)
        counts = []
        for mode in ("native", "context"):
            net = Surf(
                compact=True, fast_context=True, recall=True, energy=True, dye=True
            )
            parent = rollout(net, x)
            net.add_capacity(mode)
            y = rollout(net, x)
            torch.testing.assert_close(y, parent)
            y.mean().backward()
            self.assertGreater(float(net.extra.out.weight.grad.abs().sum()), 0)
            counts.append(sum(p.numel() for p in net.parameters()))
            with torch.no_grad():
                net.extra.out.weight.normal_(0, 0.001)
            other = Surf(**{k: v for k, v in net.config.items() if k != "family"})
            other.load_state_dict(net.state_dict())
            torch.testing.assert_close(rollout(other, x), rollout(net, x))
        self.assertEqual(*counts)

    def test_surface_attention(self):
        from rill.correspondence import Correspondence
        from rill.train import reprojection

        h, w = 5, 6
        base = torch.ones(1, 6, h, w)
        base[:, :3, :, 3:] = 0
        mv = torch.zeros(1, 2, h, w)
        mv[:, 0, :, :3] = 0.5
        mv[:, 0, :, 3:] = -0.5
        grid, _ = reprojection(mv)
        for mode in ("taps", "moments"):
            net = Correspondence(mode)
            q = base[:, : net.embed.out_channels]

            def read(q, net=net):
                memory = torch.cat([base, *net.pack(base[:, :3], q)], 1)
                return net.read(memory, grid, mv, q)

            equal = read(torch.zeros_like(q))
            torch.testing.assert_close(
                equal, torch.nn.functional.grid_sample(base, grid, align_corners=False)
            )
            mixed = read(q)
            self.assertGreater(float(mixed[0, 0, 2, 2]), 0.94)
            self.assertLess(float(mixed[0, 0, 2, 3]), 0.06)
            # Arbitrary negative and fractional vectors, including film exits.
            outside = torch.randn_like(mv) * 2
            other, _ = reprojection(outside)
            memory = torch.cat([base, *net.pack(base[:, :3], torch.zeros_like(q))], 1)
            uniform = net.read(memory, other, outside, torch.zeros_like(q))
            torch.testing.assert_close(
                uniform,
                torch.nn.functional.grid_sample(base, other, align_corners=False),
                atol=2e-6,
                rtol=2e-6,
            )

    def test_surface_recurrence(self):
        torch.manual_seed(77)
        for mode, n in (("taps", 8), ("moments", 11), ("local", 6)):
            net = Surf(
                compact=True, fast_context=True, recall=True, energy=True, dye=True
            )
            net.add_correspondence(mode)
            x = torch.rand(1, 5, 13, 13, 17)
            x[:, :, -2:] -= 0.5
            x[:, :, 3:6, :5] = 0
            self.assertEqual(net.empty_state(x[:, 0]).shape, (1, n, 13, 17))
            y = rollout(net, x)
            self.assertTrue(y.isfinite().all() and (y >= 0).all())
            y.mean().backward()
            grad = net.correspondence.embed.weight.grad
            self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)
            other = Surf(**{k: v for k, v in net.config.items() if k != "family"})
            other.load_state_dict(net.state_dict())
            torch.testing.assert_close(rollout(other, x), y)

    def test_test_archive_exchange(self):
        """Check the Linux publisher in a private miniature copy of the layout."""
        import contextlib
        import io
        import json
        import sys
        from tempfile import TemporaryDirectory

        from rill.datasets.publish_tests import (
            BACKUP,
            LEGACY,
            RENDER,
            REPORT,
            TARGET,
            run,
        )

        if sys.platform != "linux":
            self.skipTest("The render host publishes with Linux renameat2")
        with (
            TemporaryDirectory() as tmp,
            contextlib.chdir(tmp),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for path in (LEGACY, TARGET, REPORT):
                path.mkdir(parents=True)
            for i in range(1, 17):
                old = LEGACY / f"{i:02d}_clip.npz"
                new = TARGET / old.name
                np.savez(old, reference=np.zeros(4))
                old.with_suffix(".json").write_text(json.dumps({"base_seed": i}))
                if i not in RENDER:
                    for p in (old, old.with_suffix(".json")):
                        (TARGET / p.name).symlink_to("../test/" + p.name)
                    continue
                np.savez(new, reference=np.ones(4))
                meta = {
                    "name": old.stem,
                    "base_seed": i,
                    "motion_version": 2,
                    "reference_sampler": "multijitter",
                    "reference_chunk_spp": 256,
                    "reference_spp": 1024,
                    "albedo_guide_version": 2,
                }
                new.with_suffix(".json").write_text(json.dumps(meta))
                checks = {
                    "scene": old.stem,
                    "base_seed": i,
                    "mean8_over_ref": 1,
                    "bad_normals": 0,
                    "bad_depth": 0,
                    "albedo_on_miss": 0,
                    "duplicates": 0,
                    "ref_identical": 0,
                    "identical_miss": 0,
                }
                (REPORT / (old.stem + ".json")).write_text(json.dumps(checks))
                labels = ["RR", "ReLAX", *map(str, range(35))]
                table = REPORT / (old.stem + ".csv")
                table.write_text(
                    "scene,model\n" + "".join(f"{old.stem},{m}\n" for m in labels)
                )
            example = LEGACY / "04_clip.npz"
            original = example.read_bytes()
            rebuilt = (TARGET / example.name).read_bytes()
            good = table.read_text()
            table.write_text(good.replace(",RR\n", ",ReLAX\n"))
            with self.assertRaises(ValueError):
                run("install")
            self.assertFalse(BACKUP.exists())
            self.assertEqual(example.read_bytes(), original)
            table.write_text(good)
            for action in (
                "install",
                "audit",
                "install",
                "restore",
                "restore",
                "install",
                "audit",
            ):
                run(action)
                expected = (
                    (original, rebuilt) if action == "restore" else (rebuilt, original)
                )
                self.assertEqual(
                    (example.read_bytes(), (BACKUP / example.name).read_bytes()),
                    expected,
                )
                self.assertEqual(len(list(LEGACY.glob("*.npz"))), 16)
                self.assertFalse(any(f.is_symlink() for f in LEGACY.iterdir()))
                self.assertTrue(
                    (LEGACY / "16_clip.npz").samefile(TARGET / "16_clip.npz")
                )
            (BACKUP / example.name).write_bytes(b"damage")
            with self.assertRaises(ValueError):
                run("restore")
            self.assertEqual(example.read_bytes(), rebuilt)

    def test_matched_lighting(self):
        x = torch.ones(8, 24, 13, 8, 7)
        y = x[:4, :, :3].clone()
        torch.manual_seed(447)
        a, slow = pulse(x.clone(), y)
        rng = torch.get_rng_state()
        torch.manual_seed(447)
        b, instant = pulse(x.clone(), y, instant_target=True)
        torch.testing.assert_close(a, b)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        torch.testing.assert_close(instant, b[:4, :, :3])
        self.assertGreater(float((instant - slow).abs().max()), 0.01)

    def test_recapture_cache(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from rill.controls import checked_cache
        from src.data.dataset import capture_signature, compatible_prediction_cache

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "scene.npz"
            c = Path(tmp) / "cache.npz"
            np.savez(p, reference=np.ones(8))
            np.savez(c, albedo_guide_version=2)
            p.with_suffix(".json").write_text("{}")
            self.assertTrue(compatible_prediction_cache(c, 2, p))
            p.with_suffix(".json").write_text('{"motion_version":2}')
            self.assertFalse(compatible_prediction_cache(c, 2, p))
            with self.assertRaises(ValueError), checked_cache(c, p):
                pass
            np.savez(c, albedo_guide_version=2, capture_signature=capture_signature(p))
            self.assertTrue(compatible_prediction_cache(c, 2, p))
            with checked_cache(c, p) as a:
                self.assertEqual(a["albedo_guide_version"].item(), 2)
            self.assertFalse(compatible_prediction_cache(c, 1, p))
            np.savez(p, reference=np.zeros(8))
            self.assertFalse(compatible_prediction_cache(c, 2, p))
            with self.assertRaises(ValueError), checked_cache(c, p):
                pass

    def test_learned_transport(self):
        torch.manual_seed(19)
        net = Surf(compact=True, fast_context=True, recall=True, energy=True)
        seq = torch.rand(1, 4, 13, 13, 19)
        parent = rollout(net, seq)
        net.add_transport()
        same = rollout(net, seq)
        torch.testing.assert_close(parent, same)
        same.mean().backward()
        self.assertGreater(float(net.transport.weight.grad.abs().max()), 0.0)
        with torch.no_grad():
            net.transport.weight.normal_(0, 0.2)
        other = Surf(**{k: v for k, v in net.config.items() if k != "family"})
        other.load_state_dict(net.state_dict())
        seq[:, :, 3:6] = 0
        out = rollout(net, seq)
        self.assertTrue(out.isfinite().all() and (out >= 0).all())
        torch.testing.assert_close(out, rollout(other, seq))

    def test_sparse_geometry_undo(self):
        from rill.datasets.migrate_train import checks, decision, reverse, sparse

        base = {
            "depth": np.arange(24, dtype="f4").reshape(2, 3, 4),
            "position": np.zeros((2, 3, 4, 3), dtype="f4"),
            "disocclusion": np.ones((2, 3, 4), bool),
        }
        ix = np.array([1, 4, 23], dtype="i4")
        saved = sparse(base, ix)
        intended = checks(base)
        base["depth"][1, 2, 3] = -1
        base["position"][0, 0, 1] = 3
        base["disocclusion"][0, 1, 0] = False
        self.assertEqual(checks(reverse(base, ix, saved)), intended)
        with self.assertRaises(ValueError):
            decision({"decision": "review"})

    def test_registration(self):
        half = torch.tensor([0.5, 0, 0.5]).reshape(1, 3, 1, 1)
        coverage = torch.ones_like(half[:, :1])
        weighted = torch.tensor([0.5, 0, -0.5, 0]).reshape(1, 4, 1, 1)
        x, c = keyed_rgb(half, coverage, coverage, weighted)
        torch.testing.assert_close(x, torch.tensor([1.0, 0, 0]).view_as(x))
        torch.testing.assert_close(c, coverage)
        x, c = keyed_rgb(half, coverage, coverage, -torch.cat([half, coverage], 1))
        self.assertEqual(float(c.max() + x.abs().max()), 0.0)
        for mode in ("shift", "key", "both"):
            net = Surf(compact=True, fast_context=True, energy=True, recall=True)
            seq = torch.rand(1, 3, 13, 16, 19)
            base = rollout(net, seq)
            net.add_registration(mode)
            y = rollout(net, seq)
            if mode == "shift":
                torch.testing.assert_close(base, y)
            y.mean().backward()
            for block in (net.tag, net.shift):
                if block is not None:
                    self.assertGreater(float(block[-1].weight.grad.abs().max()), 0.0)
            copy = Surf(**{k: v for k, v in net.config.items() if k != "family"})
            copy.load_state_dict(net.state_dict())
            torch.testing.assert_close(y, rollout(copy, seq))

    def test_synthesis(self):
        torch.manual_seed(17)
        material_pair(8, 5, 32, "cpu")
        rng = torch.get_rng_state()
        torch.manual_seed(17)
        pair, ref = material_pair(8, 5, 32, "cpu", pigment=True)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        a, b = pair.chunk(2)
        torch.testing.assert_close(a[:, :, 3:], b[:, :, 3:])
        self.assertTrue(((ref >= 0) & ref.isfinite()).all())
        self.assertLess(float((pair[:, :, :3].mean() / ref.mean() - 1).abs()), 0.08)
        net = Surf(compact=True, fast_context=True, energy=True, recall=True)
        expected = rollout(net, a[:2, :, :, :21, :29])
        net.add_dye()
        actual = rollout(net, a[:2, :, :, :21, :29])
        torch.testing.assert_close(actual, expected)
        actual.mean().backward()
        self.assertGreater(float(net.dye.weight.grad.abs().max()), 0.0)

    def test_surface(self):
        x = torch.zeros(1, 3, 7, 9)
        x[:, :, :, 4:] = 1.0
        score = x.new_full((1, 8, 7, 9), -40.0)
        score[:, 3] = 40
        out = gather_surface(x, score)
        torch.testing.assert_close(out[:, :, :, 1:], x[:, :, :, :-1])
        torch.testing.assert_close(gather_surface(x + 5, score), out + 5)
        for mode in ("display", "prior"):
            net = Surf(
                compact=True, fast_context=True, energy=True, recall=True, surface=mode
            )
            seq = torch.rand(1, 3, 13, 16, 19)
            y = rollout(net, seq)
            self.assertTrue(y.isfinite().all() and (y >= 0).all())
            y.mean().backward()
            self.assertGreater(float(net.affinity.weight.grad.abs().max()), 0.0)
            copy = Surf(**{k: v for k, v in net.config.items() if k != "family"})
            copy.load_state_dict(net.state_dict())
            torch.testing.assert_close(y, rollout(copy, seq))

    def test_budget(self):
        from rill.reports.by_budget import timing

        row = {
            "model": "example",
            "trt_13_p50_ms": "2.91",
            "trt_13_p95_ms": "3",
            "trt_14_p50_ms": "2.84",
            "trt_14_p95_ms": "3.01",
        }
        self.assertEqual(timing(row), (2.91, 3.01, 3.5))
        row["trt_14_p95_ms"] = "2.98"
        self.assertEqual(timing(row), (2.91, 3.0, 3))
        row["trt_14_p95_ms"] = "1.5"
        with self.assertRaises(ValueError):
            timing(row)
        row["trt_14_p95_ms"] = ""
        self.assertEqual(timing(row)[2], "unverified")

    def test_profile(self):
        x = np.array(
            [[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0.25, 0.75, 1, 1, 1]], dtype=float
        )
        center, width, step, central, _ = shape(x, np.ones(2))
        np.testing.assert_array_equal(center, 0.0)
        np.testing.assert_array_equal(step, 1.0)
        self.assertGreater(width[1], width[0])
        self.assertGreater(central[0], central[1])
        ref = (
            torch.tensor(x[0], dtype=torch.float32)
            .view(1, 1, 1, 1, 8)
            .expand(1, 4, 3, 12, 8)
        )
        pair = ref[None].repeat(2, 1, 1, 1, 1, 1)
        self.assertEqual(float(profile_loss(pair, ref)), 0.0)
        pair[1, ..., 3:5] = 0.5
        loss = profile_loss(pair.requires_grad_(), ref)
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        self.assertTrue(pair.grad.isfinite().all())

    def test_modulation(self):
        net = Surf(compact=True, fast_context=True, energy=True, recall=True)
        x = torch.rand(1, 4, 13, 16, 19)
        initial = rollout(net, x)
        net.add_modulation()
        changed = rollout(net, x)
        torch.testing.assert_close(initial, changed)
        changed.mean().backward()
        self.assertGreater(float(net.decode[-1].weight.grad[:, 8:].abs().max()), 0.0)
        copy = Surf(**{k: v for k, v in net.config.items() if k != "family"})
        copy.load_state_dict(net.state_dict())
        torch.testing.assert_close(rollout(copy, x), changed)

    def test_histories(self):
        x = np.arange(16, dtype=float).reshape(2, 8)
        old, new, cross, ratio = memory_contrast(x, x, -x, -x)
        np.testing.assert_array_equal(ratio, 1)
        np.testing.assert_array_equal(new + cross, 0)
        _, _, _, ratio = memory_contrast(x, -x, x, -x)
        np.testing.assert_array_equal(ratio, 0)
        _, _, cross, ratio = memory_contrast(x, -x, -x, x)
        np.testing.assert_array_equal(ratio, 0)
        np.testing.assert_allclose(old, cross)

    def test_motion_track_loss(self):
        flow = torch.zeros(1, 32, 2, 8, 32)
        flow[:, :, 0] = -1
        x = torch.rand(3, 8, 32)
        ref = torch.stack([x.roll(i, -1) for i in range(32)])[None]
        pred = ref[None].repeat(2, 1, 1, 1, 1, 1)
        self.assertLess(float(track_stability(pred, ref, flow)), 1e-6)
        pred[0, :, 22:, 0] += 0.2
        cost = track_stability(pred.requires_grad_(), ref, flow)
        self.assertGreater(float(cost.detach()), 0.0005)
        cost.backward()
        self.assertTrue(pred.grad.isfinite().all())
        flow.fill_(96)
        self.assertEqual(float(track_stability(pred.detach(), ref, flow)), 0.0)

    def test_slow_gains(self):
        x = torch.zeros(2, 32, 3)
        x[:, 6:, 0] = 1
        delayed = delayed_gain(x, slow=True)
        self.assertTrue(torch.equal(delayed[:, :6], x[:, :6]))
        self.assertLess(float(delayed[0, 6, 0]), float(delayed_gain(x)[0, 6, 0]))
        self.assertTrue((delayed[:, 7:, 0] > delayed[:, 6:-1, 0]).all())

    def test_selective_lighting(self):
        x = torch.zeros(1, 16, 3)
        x[:, 3:9] = torch.tensor([1.0, 0.0, -1.0])
        target = delayed_gain(x)
        self.assertEqual(target[:, :3].abs().max(), 0)
        self.assertAlmostEqual(target[0, 3, 0].item(), 0.077, places=5)
        self.assertGreater(target[0, 8, 0], target[0, 9, 0])
        self.assertGreater(target[0, 9, 0], 0.0)
        self.assertTrue(torch.allclose(delayed_gain(x * 0 + 1), x * 0 + 1))
        pair, truth = layered_pair(2, 12, 32, "cpu")
        original = pair.clone()
        a, b = pulse(pair, truth)
        torch.testing.assert_close(original[:, :, 3:], a[:, :, 3:])
        self.assertEqual(truth.shape, b.shape)
        pred = b.repeat(2, 1, 1, 1, 1)
        mv = a[:2, :, -2:]
        self.assertEqual(float(chroma_stability(pred, b, mv)), 0)
        pred[:, ::2, 0] *= 2.0
        cost = chroma_stability(pred.requires_grad_(), b, mv)
        self.assertGreater(cost, 0)
        cost.backward()
        self.assertTrue(pred.grad.isfinite().all())

    def test_tide_history(self):
        x, _ = layered_pair(1, 5, 37, "cpu")
        net = Surf(compact=True, fast_context=True, energy=True, recall=True)
        net.add_tide()
        h = net.empty_state(x[:, 0])
        self.assertEqual(h.shape[1], 9)
        y, state = net(*x[:, 0].split(CHANNELS, 1), h)
        torch.testing.assert_close(state[:, :3], state[:, 6:])
        torch.testing.assert_close(y, state[:, :3])
        result = rollout(net, x)
        result.mean().backward()
        self.assertGreater(net.stem.weight.grad[4].abs().max().item(), 0)
        self.assertGreater(net.stem.weight.grad[5].abs().max().item(), 0)
        clone = Surf(**{k: v for k, v in net.config.items() if k != "family"})
        clone.load_state_dict(net.state_dict())
        torch.testing.assert_close(rollout(clone, x), result)

    def test_light_probe(self):
        shape = (len(signal()), 128, 96, 3)
        baseline = np.ones(shape, dtype=np.float32)
        for axis in ("color", "energy"):
            image = np.broadcast_to(baseline[:, :1, :1], (len(signal()), 512, 512, 3))
            driven_color = driven({"color": image}, axis)["color"][:, 384:, 149:245]
            resp = patches(driven_color)[axis].mean((1, 2))
            np.testing.assert_allclose(resp, signal(), atol=5.0e-6)

    def test_paired_contrast_diagnostics(self):
        x = torch.zeros(8, 32, 32)
        x[:, :, 16:] = 1
        mv = torch.zeros(8, 2, 32, 32)
        draws = torch.stack([x, x])
        right = scores(x, draws, mv)
        flat = scores(x * 0, draws, mv)
        self.assertEqual(flat["pixels"], 0)
        self.assertIsNone(flat["gain"])
        self.assertAlmostEqual(right["gain"], 1.0)
        self.assertEqual(right["error"] + right["jitter"] + right["random"], 0.0)
        self.assertAlmostEqual(scores(x, draws * 0.5, mv)["gain"], 0.5)
        noisy = scores(x, torch.stack([x * 1.25, x * 0.75]), mv)
        self.assertAlmostEqual(noisy["gain"], 1.0, places=5)
        self.assertGreater(noisy["random"], 0.0)
        draws[:, ::2] *= 0.5
        self.assertGreater(scores(x, draws, mv)["jitter"], 0.0)

    def test_medium_transfer(self):
        ref = torch.zeros(2, 1, 32, 32)
        ref[:, :, :, 16:] = 1
        err = torch.zeros_like(ref).repeat(2, 1, 1, 1)
        self.assertAlmostEqual(medium_loss(ref, err).item(), 0, places=6)
        self.assertAlmostEqual(medium_loss(ref, err + 0.2).item(), 0, places=5)
        soft = -0.4 * ref.repeat(2, 1, 1, 1)
        soft.requires_grad_()
        cost = medium_loss(ref, soft)
        self.assertGreater(cost.item(), 0.25)
        cost.backward()
        self.assertLess(float((soft.grad * ref.repeat(2, 1, 1, 1)).sum()), 0)
        self.assertGreater(medium_loss(ref, torch.cat([ref, -ref])).item(), 0)
        halo = err.clone()
        halo[:, :, :, 11:14] = 0.36
        self.assertGreater(medium_loss(ref, halo).item(), 0)

    def test_exact_hold_training_copy(self):
        ids = np.ones((2, 4, 4), int)
        depth = np.ones_like(ids, dtype=np.float32)
        camera = np.zeros((2, 4, 4), float)
        self.assertTrue(correction(ids, depth, camera, 1, 1).all())
        for field in (ids, depth, camera):
            field[0, 1, 1] += 1
            with self.assertRaises(ValueError):
                correction(ids, depth, camera, 1, 1)
            field[0, 1, 1] -= 1
        x = np.ones((32, 128, 128, 37), dtype="f2")
        repair_copy(x, np.array([1]))
        self.assertTrue((x[0, 0, 1, -2:] == 0).all())
        self.assertTrue((x[0, 0, 1, :-2] == 1).all())
        self.assertTrue((x[0, 0, 0] == 1).all())
        with self.assertRaises(ValueError):
            repair_copy(x.view(), np.array([3]))

    def test_supplement_mesh_and_seed_separation(self):
        meshes = set()
        seeds = set()
        start = set()
        sizes = {}
        for split, total in COUNTS.items():
            sizes[split] = set()
            for i in range(total):
                meta = recipe(split, i)
                self.assertNotIn(meta["geometry_seed"], seeds)
                seeds.add(meta["geometry_seed"])
                self.assertTrue(all(abs(meta["ray_seed"] - s) >= 100000 for s in start))
                start.add(meta["ray_seed"])
                shape = cut_stone(
                    np.random.default_rng(meta["geometry_seed"]), split == "validation"
                )
                digest = hashlib.sha256(shape.encode()).hexdigest()
                self.assertNotIn(digest, meshes)
                meshes.add(digest)
                meta.update(mesh_sha256=digest)
                check_identity(meta, split, i)
                with self.assertRaises(ValueError):
                    check_identity({**meta, "split": "test"}, split, i)
                with self.assertRaises(ValueError):
                    check_identity({**meta, "mesh_sha256": "bad"}, split, i)
                # Every shared edge belongs to two faces with opposite winding.
                sizes[split].add(
                    sum(line.startswith("v ") for line in shape.splitlines())
                )
                edges = Counter()
                for line in shape.splitlines():
                    if line.startswith("f "):
                        a, b, c = map(int, line.split()[1:])
                        edges.update([(a, b), (b, c), (c, a)])
                self.assertTrue(edges)
                self.assertTrue(
                    all(n == 1 and edges[b, a] == 1 for (a, b), n in edges.items())
                )
        self.assertTrue(sizes["train"].isdisjoint(sizes["validation"]))
        with self.assertRaises(ValueError):
            recipe("test", 0)

    def setUp(self):
        np.random.seed(2)
        torch.manual_seed(26)
        self.model = Rill(native_guides=True, feedback=True, agreement=True)

    def test_paving_color_integrates_linear_light_and_lag_sign(self):
        image = np.zeros((512, 512, 3), dtype="f4")
        # A quarter of the leftmost patch has eight times as much blue as red.
        image[384:400, 149:165, 0] = 1
        image[384:388, 149:165, 2] = 8
        data = tiles(image)
        self.assertEqual(data.shape, (8, 6))
        self.assertAlmostEqual(float(data[0, 0]), 1.0, places=3)
        self.assertEqual(np.count_nonzero(data), 1)
        truth = np.random.randn(120, 8, 6)
        for r in summary("delay", np.roll(truth, 6, axis=0), truth):
            self.assertEqual(r["lag"], 6)
            self.assertEqual(r["best_mae"], 0.0)

    def test_region_contrast_and_spill(self):
        guide = np.full((2, 32, 32), 0.14, dtype="f4")
        rgb = np.random.rand(2, 32, 32, 3).astype("f4")
        for row in measure(16, guide, rgb, {"copy": rgb}, 1.0, rgb):
            self.assertAlmostEqual(row["medium"], 1.0)
            self.assertAlmostEqual(row["fine"], 1.0)
            self.assertEqual(row["bias"], 0.0)
        guide.fill(0.0)
        guide[:, :, 16] = 0.43
        rgb.fill(0)
        halo = rgb.copy()
        halo[:, :, 17:19] = 1
        rows = {r["region"]: r for r in measure(16, guide, rgb, {"halo": halo}, 1.0)}
        self.assertGreater(rows["near"]["bias"], 0)
        self.assertEqual(rows["far"]["bias"], 0)
        self.assertIsNone(rows["near"]["fine"])

    def test_glass_metrics(self):
        rough = np.ones((104, 40, 48), dtype="f4")
        rough[:, :, 8:40] = 0.105
        ref = np.random.rand(104, 40, 48, 3).astype("f4")
        seq = {
            "roughness": rough,
            "reference": ref,
            "motion_vectors": np.zeros((104, 40, 48, 2)),
        }
        rows = list(glass_metrics(seq, {"perfect": ref}, 1.0))
        self.assertEqual(len(rows), 6)
        for r in rows:
            self.assertAlmostEqual(r["fine"], 1.0)
            self.assertAlmostEqual(r["medium"], 1.0)
            self.assertEqual(r["jitter"], 0)
            self.assertEqual(r["light_error"], 0)
        single = {key: v[:1] for key, v in seq.items()}
        native = list(glass_metrics(single, {"perfect": ref[:1]}, 1.0, ref[:1]))
        self.assertEqual(len(native), 3)

    def test_motion_outside_frame_and_zero_albedo(self):
        x = torch.rand(1, 13, 39, 58)
        x[:, 3:6].zero_()
        x[:, 11:] = 999
        empty = self.model.empty_state(x)
        args = x.split(CHANNELS, 1)
        fresh, state = self.model(*args, empty)
        output, _ = self.model(*args, state)
        torch.testing.assert_close(fresh, output)
        self.assertEqual(tuple(output.shape), (1, 3, 39, 58))
        self.assertTrue(output.isfinite().all() and (output >= 0).all())

    def test_motion_loss_rejects_jitter_and_blur(self):
        x = torch.arange(32)
        edge = x[None, :] > (torch.arange(10)[:, None] + 8)
        ref = edge[None, :, None, None].expand(1, 10, 3, 32, 32).float() + 0.1
        flow = torch.zeros(1, 10, 2, 32, 32)
        flow[:, :, 0] = -1
        prediction = ref.repeat(2, 1, 1, 1, 1)

        def loss(a):
            return objectives(a, ref, flow, glide=True)[-1]

        self.assertAlmostEqual(loss(prediction).item(), 0.0, places=6)
        self.assertGreater(loss(prediction * 0.5 + 0.3).item(), 0.01)
        prediction[:, ::2] = prediction[:, ::2].roll(1, -1)
        cost = loss(prediction.requires_grad_())
        self.assertGreater(cost.item(), 0.1)
        cost.backward()
        self.assertTrue(prediction.grad.isfinite().all())
        y = ref[0, :, 0]
        m = torch.ones_like(y[1:-1], dtype=torch.bool)
        guide = torch.full_like(y, 0.24)
        clean = jitter(y, y, y, flow[0], guide, m)
        self.assertEqual(clean["jitter"], 0)
        off = prediction[0, :, 0].detach()
        shared = jitter(y, off, off, flow[0], guide, m)
        self.assertGreater(shared["shared_rms"], 0.01)
        self.assertEqual(shared["random_rms"], 0)
        m[:2] = False
        trace = []
        noisy = jitter(y, off, y, flow[0], guide, m, trace)
        self.assertEqual(len(trace), 8)
        self.assertEqual(trace[:2], [None, None])
        self.assertTrue(all(v > 0 for v in trace[2:]))
        self.assertGreater(noisy["random_rms"], 0.01)

    def test_sparkle_cost(self):
        y = torch.zeros(4, 1, 24, 24)
        y[..., 12] = 2
        err = torch.zeros_like(y).repeat(2, 1, 1, 1)
        self.assertAlmostEqual(sparkle_loss(y, err).item(), 0)
        self.assertGreater(sparkle_loss(y, -y.repeat(2, 1, 1, 1)).item(), 0.1)
        err[0, 0, 8, 12] = 2
        v = sparkle_loss(y, err.requires_grad_())
        self.assertGreater(v.item(), 0)
        v.backward()
        self.assertTrue(err.grad.isfinite().all())

    def test_native_fusion_initialization(self):
        x, r = material_pair(2, 6, 35, "cpu")
        self.assertEqual(r.shape, (2, 6, 3, 35, 35))
        torch.testing.assert_close(x[:2, :, 3:], x[2:, :, 3:])
        self.assertFalse(torch.equal(x[:2, :, :3], x[2:, :, :3]))
        self.assertGreaterEqual(r.min().item(), 0)
        net = Surf(compact=True, fast_context=True, energy=True, recall=True)
        facet = add_facet(net)
        y = rollout(facet, x)
        torch.testing.assert_close(y, rollout(net, x), rtol=2e-5, atol=2e-6)
        y.mean().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in facet.parameters()))

    def test_overlapping_decoder(self):
        x, _ = layered_pair(1, 5, 37, "cpu")
        net = Surf(compact=True, fast_context=True, energy=True, recall=True)
        expected = rollout(net, x).detach()
        net.add_overlap()
        result = rollout(net, x)
        torch.testing.assert_close(result, expected, atol=2e-6, rtol=2e-5)
        result.mean().backward()
        self.assertGreater(net.decode[-1].weight.grad[:, :, 0].abs().max().item(), 0)

    def test_cubic_reprojection_extreme_edges(self):
        x, _ = layered_pair(1, 5, 37, "cpu")
        net = Surf(compact=True, fast_context=True, energy=True, recall=True)
        net.use_cubic()
        x[:, :, -2:] = 0.5
        state = net.empty_state(x[:, 0])
        state[:, :3, :, 18:] = 1000
        state[:, 4] = 1
        for frame in x.unbind(1):
            y, state = net(*frame.split(CHANNELS, 1), state)
            self.assertTrue(torch.isfinite(state).all())
            self.assertGreaterEqual(y.min().item(), 0.0)
        y.mean().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in net.parameters()))

    def test_separate_rim_track(self):
        x, _ = layered_pair(1, 5, 37, "cpu")
        net = Surf(compact=True, fast_context=True, energy=True, recall=True)
        expected = rollout(net, x).detach()
        net.add_rim()
        result = rollout(net, x)
        torch.testing.assert_close(result, expected)
        result.mean().backward()
        self.assertGreater(net.rim.weight.grad.abs().max().item(), 0)
        state = net.empty_state(x[:, 0])
        self.assertEqual(state.size(1), 7)
        state[:, 4] = 1
        x[:, 0, -2:] = 0
        a, h = net(*x[:, 0].split(CHANNELS, 1), state)
        state = state.clone()
        state[:, 6] = 0.5
        b, k = net(*x[:, 0].split(CHANNELS, 1), state)
        torch.testing.assert_close(h[:, :6], k[:, :6])
        torch.testing.assert_close(b, a * float(np.exp(0.25)))

    def test_motion_conditioning(self):
        x, _ = layered_pair(1, 5, 37, "cpu")
        net = Surf(compact=True, fast_context=True, energy=True, recall=True)
        baseline = rollout(net, x).detach()
        net.add_motion()
        out = rollout(net, x)
        torch.testing.assert_close(out, baseline)
        out.mean().backward()
        self.assertGreater(net.motion.weight.grad.abs().max().item(), 0)
        twin = Surf(**{k: v for k, v in net.config.items() if k != "family"})
        twin.load_state_dict(net.state_dict())
        torch.testing.assert_close(rollout(twin, x), baseline)

    def test_sparse_views_and_shoulders(self):
        x, r = bevel_pair(5, 8, 32, "cpu")
        self.assertEqual(x.shape, (10, 8, 13, 32, 32))
        self.assertEqual(r.shape, (5, 8, 3, 32, 32))
        torch.testing.assert_close(x[:5, :, 3:], x[5:, :, 3:])
        self.assertTrue(x.isfinite().all() and (r >= 0).all())
        self.assertTrue((x[:, :, 3:6].sum(2) == 0).any())
        self.assertFalse(torch.equal(x[:5, :, :3], x[5:, :, :3]))
        x, r = layered_pair(5, 10, 35, "cpu")
        self.assertEqual(x.shape, (10, 10, 13, 35, 35))
        torch.testing.assert_close(x[:5, :, 3:], x[5:, :, 3:])
        self.assertTrue(x.isfinite().all() and (r >= 0).all())
        self.assertFalse(torch.equal(x[:5, :, :3], x[5:, :, :3]))
        torch.testing.assert_close(
            x[:, :, 6:9].norm(dim=2), torch.ones_like(x[:, :, 0])
        )
        x, r = fluted_pair(3, 10, 26, "cpu")
        self.assertEqual(x.shape, (6, 10, 13, 26, 26))
        torch.testing.assert_close(x[:3, :, 3:], x[3:, :, 3:])
        self.assertTrue(x.isfinite().all() and (r >= 0).all())
        x, r = material_pair(2, 6, 36, "cpu")
        pair, truth = sparse_pair(x, r)
        torch.testing.assert_close(x[:, :, 3:], pair[:, :, 3:])
        self.assertEqual(truth.shape, r.shape)
        self.assertTrue(pair.isfinite().all() and (truth >= 0).all())
        y = torch.zeros(1, 1, 32, 32)
        y[..., 16:] = 1
        err = torch.zeros_like(y).repeat(2, 1, 1, 1)
        self.assertEqual(float(boundary_loss(y, err)), 0.0)
        err[:, :, :, 15] = 0.3
        self.assertGreater(float(boundary_loss(y, err)), 0.0)

    def test_shifted_attention_odd_border(self):
        x = torch.randn(1, 48, 9, 17, requires_grad=True)
        mod = shifted_context()
        torch.testing.assert_close(mod(x), x)
        # Probe both sides of a boundary between neighboring windows.
        for layer in mod:
            torch.nn.init.normal_(layer.out.weight, std=0.01)
        mod(x)[0, :, 4, 5].sum().backward()
        self.assertTrue(x.grad.isfinite().all())
        self.assertGreater(x.grad[0, :, 4, 6].abs().sum().item(), 0.0)
        self.assertEqual(x.grad[0, :, :, 16].abs().sum().item(), 0.0)

    def test_surf_models_and_optional_features(self):
        x, target = views(torch.rand(1, 5, 39, 58, 37), True, True)
        for compact in (True, False):
            base = Surf(compact=compact)
            model = Surf(compact=compact, energy=True, attention=True)
            model.load_state_dict(base.state_dict(), strict=False)
            y = rollout(model, x)
            torch.testing.assert_close(y, rollout(base, x))
            self.assertEqual(
                model.empty_state(x[:, 0]).shape, (2, 5, *target.shape[-2:])
            )
            loss = objectives(y, target, x[:1, :, -2:], True, True, True, True, True)
            self.assertEqual(len(loss), 11)
            loss.sum().backward()
            self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))

    def test_long_windows_disjoint(self):
        for i in range(264):
            a, b = positions(i)
            self.assertTrue(all(0 <= v <= 256 for v in a + b))
            self.assertGreaterEqual(max(abs(x - y) for x, y in zip(a, b)), 128)

    def test_independent_readout(self):
        x = torch.rand(2, 13, 39, 58)
        prior = torch.rand(2, 5, 39, 58)
        args = x.split(CHANNELS, 1)
        base = Surf(compact=True, fast_context=True, scale_side=8, energy=True)
        net = split_readout(base)
        before, history = base(*args, prior)
        torch.testing.assert_close((before, history), net(*args, prior))
        with torch.no_grad():
            net.readout.bias[-1] += 0.15
        image, updated = net(*args, prior)
        torch.testing.assert_close(updated, history)
        self.assertTrue((image > before).all())
        image.mean().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in net.parameters()))

    def test_learned_recall_preserves_swift_and_trains(self):
        base = Surf(compact=True, fast_context=True, scale_side=8, energy=True)
        net = add_recall(base)
        frames = torch.rand(2, 5, 13, 39, 58)
        self.assertEqual(net.empty_state(frames[:, 0]).shape, (2, 6, 39, 58))
        y = rollout(net, frames)
        torch.testing.assert_close(y, rollout(base, frames), rtol=1e-5, atol=2e-6)
        y[:, -1].mean().backward()
        self.assertGreater(float(net.stem.weight.grad[7].abs().sum()), 0)
        self.assertGreater(float(net.decode[1].weight.grad[:, 7].abs().sum()), 0)
        with torch.no_grad():
            net.stem.bias[7].add_(0.5)
        z = rollout(net, frames)
        torch.testing.assert_close(y[:, 0], z[:, 0])
        self.assertGreater(float((y[:, -1] - z[:, -1]).abs().mean().detach()), 0)

    def test_lag_applies_only_to_artificial_training_light(self):
        x = torch.ones(2, 24, 16, 16, 37)
        # A dark, moving stripe must stay at the same time and position.
        for t in range(24):
            x[:, t, :, t % 16, :27] = 0

        def draw(lag):
            np.random.seed(1)
            torch.manual_seed(272)
            return views(x.clone(), True, True, False, lag)

        obs, immediate = draw(False)
        same, delayed = draw(True)
        torch.testing.assert_close(same, obs, atol=0, rtol=0)
        torch.testing.assert_close(immediate[:, :8], delayed[:, :8], atol=0, rtol=0)
        self.assertTrue(torch.equal(immediate == 0, delayed == 0))
        delta = (immediate - delayed).abs().mean((0, 2, 3, 4))
        self.assertGreater(float(delta.max()), 0.01)
        self.assertLess(float(delta[-1]), float(delta.max()) / 3)
        self.assertTrue(torch.equal(views(x, False)[1], views(x, False, lag=True)[1]))

    def test_paired_highlight(self):
        black = torch.zeros(16, 16, 32, 48, 3)
        colors, target = caustic([black, black], black, torch.ones(16, 1, 1, 1, 1))
        self.assertGreater(float((colors[0] - colors[1]).abs().sum()), 0)
        for obs in colors:
            self.assertEqual(obs.shape, target.shape)
            self.assertTrue((obs[target == 0] == 0).all())
            self.assertLess(abs(float((obs - target).sum() / target.sum())), 0.06)
        self.assertTrue((black == 0).all())

    def test_native_stem_transfer(self):
        source = Surf(compact=True, energy=True, scale_side=8)
        model = transfer_context(source)
        torch.testing.assert_close(source.stem.weight, model.stem.weight)
        x = torch.rand(1, 13, 39, 58)
        y, state = model(*x.split(CHANNELS, 1), model.empty_state(x))
        self.assertEqual(y.shape, (1, 3, 39, 58))
        self.assertEqual(state.shape, (1, 5, 39, 58))
        y.mean().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))

    def test_reflection_with_static_primary_motion(self):
        x = torch.zeros(16, 1, 64, 64)
        x[:6, :, :, 32:] = 1
        pred = x.clone()
        pred[6:10] = x[2:6] * 0.3
        mask = torch.ones_like(x, dtype=torch.bool)
        self.assertAlmostEqual(residue(x, pred, mask, 4)[0], 0.3, places=5)
        ramp = torch.arange(16).float().view(16, 1, 1, 1).expand_as(x)
        self.assertAlmostEqual(prompt_response(ramp, ramp - 2, mask, 4)[0], 2)
        ref = x.repeat(1, 3, 1, 1)[None]
        flow = torch.zeros(1, 16, 2, 64, 64)
        v = pred.repeat(1, 3, 1, 1)[None].repeat(2, 1, 1, 1, 1).requires_grad_()
        costs = objectives(v, ref, flow, reflection=True)
        self.assertGreater(float(costs[-2].detach()), 0)
        costs.sum().backward()
        self.assertTrue(v.grad.isfinite().all())

    def test_recurrent_gradients(self):
        frames = torch.rand(1, 5, 24, 24, 37)
        x, y = views(frames, False)
        x.requires_grad_()
        out = rollout(self.model, x)
        loss = objectives(out, y, x[:1, :, -2:])
        loss.sum().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in self.model.parameters()))
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_detail_branch_preserves_base_at_initialization(self):
        x = torch.rand(1, 13, 39, 58)
        net = Rill(native_guides=True, feedback=True, agreement=True, fine=True)
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                net.get_parameter(name)[: p.shape[0]].copy_(p)
        args = x.split(CHANNELS, 1)
        empty = self.model.empty_state(x)
        torch.testing.assert_close(net(*args, empty), self.model(*args, empty))

    def test_trail_direction(self):
        ref = torch.zeros(4, 3, 64, 64)
        ref[:2, :, :, 32:] = 1
        mask = torch.ones(4, 1, 64, 64, dtype=torch.bool)
        for share in [0.0, 0.25, 1.0]:
            pred = ref.clone()
            pred[2:] = share * ref[:2]
            result = trail_projection(pred, ref, mask)
            self.assertAlmostEqual(result["trail"], share, places=5)
        self.assertIsNone(trail_projection(ref, ref, ~mask)["trail"])

    def test_native_branch_preserves_parent_and_trains(self):
        x = torch.rand(1, 13, 39, 58)
        net = Rill(**{**self.model.config, "pixel": True})
        net.load_state_dict(self.model.state_dict(), strict=False)
        args = x.split(CHANNELS, 1)
        empty = self.model.empty_state(x)
        result = net(*args, empty)
        torch.testing.assert_close(result, self.model(*args, empty))
        result[0].mean().backward()
        self.assertGreater(float(net.native_gain[-1].weight.grad.abs().max()), 0)

    def test_width_and_thin_line(self):
        ref = torch.zeros(3, 64, 64)
        ref[:, :, 32:] = 1
        ref[:, :, 12] = 1
        blur = torch.nn.functional.avg_pool2d(ref, (1, 3), 1, (0, 1))
        clean, soft = resolution(ref, {"clean": ref, "soft": blur})
        self.assertAlmostEqual(clean["width_px"], 0.8)
        self.assertGreater(soft["width_px"], clean["width_px"])
        self.assertAlmostEqual(soft["line_transfer"], 1 / 3)
        self.assertAlmostEqual(clean["step_transfer"], 1)
        self.assertAlmostEqual(clean["pair_coverage"], 1)
        broken = ref.clone()
        broken[:, ::2, 12] = 2
        broken[:, 1::2, 12] = 0
        result = next(resolution(ref, {"dots": broken}))
        self.assertAlmostEqual(result["line_transfer"], 1)
        self.assertAlmostEqual(result["pair_coverage"], 0)

    def test_line_audit_and_training_weight(self):
        x = torch.zeros(3, 32, 48, 3)
        x[:, :, 13] = 1
        x[:, :, 27:] = 1
        for scene in (x, x.transpose(1, 2)):
            empty = torch.zeros_like(scene)
            for guide in (scene, empty):
                stats = count(scene, scene, guide, empty)
                self.assertEqual(stats["sites"], 60)
                self.assertEqual(stats["close"], 60)
                self.assertEqual(stats["guided"], 60 if guide is scene else 0)
        y = x[..., 0].unsqueeze(1)
        error = torch.zeros_like(y).repeat(2, 1, 1, 1)
        error[..., 27:] = -1
        self.assertEqual(float(line_loss(y, error)), 0)
        error[..., 1::2, 13] = -1
        error.requires_grad_()
        cost = line_loss(y, error)
        self.assertGreater(float(cost.detach()), 0)
        torch.testing.assert_close(
            cost, line_loss(y.transpose(2, 3), error.transpose(2, 3))
        )
        cost.backward()
        self.assertTrue(error.grad.isfinite().all())
        self.assertLess(float(error.grad[..., 1::2, 13].mean()), 0)
        # A lone firefly should not attract weight, even against a flat input.
        dot = y.new_zeros(y.shape)
        dot[..., 12, 13] = 1
        self.assertEqual(float(line_loss(dot, -dot.repeat(2, 1, 1, 1))), 0)

    def test_equal_energy_strokes(self):
        x = np.zeros((32, 512, 512, 1), dtype=np.uint8)
        steady = perturb(x, 1, "steady")
        energy = steady.sum((2, 3))
        self.assertEqual(energy.sum(), 1536 * 8)
        for mode in ("moving", "flash", "scattered"):
            p = perturb(x, 1, mode)
            if mode != "scattered":
                np.testing.assert_equal(steady[19], p[19])
            if mode != "flash":
                np.testing.assert_equal(energy, p.sum((2, 3)))
            else:
                self.assertEqual(p.sum(), 1536)
            self.assertFalse(p[20:].any())
        self.assertFalse(x.any())

    def test_origin_change(self):
        x = np.random.default_rng(216).random((5, 84, 108, 3), dtype=np.float32)
        flow = x[..., :2]
        matrices = np.eye(4)[None]
        seq = {"color": x, "motion_vectors": flow, "camera": matrices}
        y = moved(seq, 24)
        np.testing.assert_equal(y["motion_vectors"][:, :, 24:], flow[:, :, :-24])
        self.assertIs(y["camera"], matrices)
        np.testing.assert_equal(crop(x, 0.72, 0, 28), crop(y["color"], 0.72, 24, 28))

    def test_native_contrast_loss(self):
        x, target = views(torch.rand(1, 5, 24, 24, 37), False)
        net = Rill(
            native_guides=True, feedback=True, agreement=True, pixel=True, context=True
        )
        output = rollout(net, x)
        losses = objectives(output, target, x[:1, :, -2:], True, True, True, True)
        self.assertEqual(len(losses), 10)
        self.assertGreater(float(losses[-1].detach()), 0)
        losses.sum().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in net.parameters()))
        same = objectives(
            target.repeat(2, 1, 1, 1, 1), target, x[:1, :, -2:], contrast=True
        )
        self.assertEqual(float(same[-1]), 0)

    def test_grid_transfer(self):
        x = torch.rand(1, 13, 39, 58)
        net = denser_grid(self.model)
        torch.testing.assert_close(net.head.weight[:14], self.model.head.weight[:14])
        torch.testing.assert_close(net.head.weight[-1], self.model.head.weight[-1])
        y, state = net(*x.split(CHANNELS, 1), net.empty_state(x))
        self.assertEqual(y.shape, (1, 3, 39, 58))
        self.assertEqual(state.shape, (1, 16, 20, 29))

    def test_quiet_flash(self):
        r = torch.zeros(6, 3, 32, 32)
        flow = torch.zeros(6, 2, 32, 32)
        dis = torch.zeros(6, 1, 32, 32, dtype=torch.bool)
        self.assertEqual(quiet_pulses(r, r, flow, dis), 0)
        p = r.clone()
        p[3] = 1
        self.assertAlmostEqual(quiet_pulses(p, r, flow, dis), 1)


if __name__ == "__main__":
    unittest.main()
