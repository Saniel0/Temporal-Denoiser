"""CPU tests for the publication, dataset and shared model paths."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from rill.datasets import long_windows
from rill.evaluate import sequence_frames
from rill.inference import PackedFrame
from rill.layers import CHANNELS
from rill.model import Rill
from rill.playback import interval
from rill.surf import Surf


class ReleaseTests(unittest.TestCase):
    def test_seek(self):
        for request, expected in [
            (None, (0, 100)),
            ("bytes=18-22", (18, 23)),
            ("bytes=5-", (5, 100)),
            ("bytes=85-120", (85, 100)),
            ("bytes=-12", (88, 100)),
            ("bytes=-300", (0, 100)),
        ]:
            self.assertEqual(interval(request, 100), expected)
        for request in (
            "bytes=100-",
            "bytes=5-2",
            "bytes=2-5,8-9",
            "bits=1-2",
            "bytes=-0",
            "bytes=-",
        ):
            with self.assertRaises(ValueError):
                interval(request, 100)

    def test_motion_metadata(self):
        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(long_windows, "DATA", Path(name)),
            patch("rill.datasets.flow_repair.fingerprint", return_value="a"),
        ):
            d = Path(name)
            (d / "fresh.json").write_text(json.dumps({"motion_version": 2}))
            (d / "fixed.json").write_text(
                json.dumps(
                    {
                        "motion_version": 1,
                        "motion_guide_version": 2,
                        "motion_guide_fingerprint": "a",
                    }
                )
            )
            long_windows.versioned(d, ["fresh", "fixed"])
            self.assertEqual(
                json.loads((d / "guides.json").read_text()),
                {"fresh": "a", "fixed": "a"},
            )
            for meta in (
                {"motion_version": 1},
                {"motion_guide_version": 2, "motion_guide_fingerprint": "b"},
            ):
                (d / "other.json").write_text(json.dumps(meta))
                with self.assertRaises(ValueError):
                    long_windows.versioned(d, ["fresh", "other"])

    @torch.inference_mode()
    def test_packed_sequence(self):
        frames = torch.rand(3, 1, sum(CHANNELS), 25, 41)
        for model in [Rill(), Surf(compact=True, fast_context=True, recall=True)]:
            wrapper = PackedFrame(model)
            history = wrapper.initial_state(frames[0])
            packed = []
            for frame in frames:
                rgb, history = wrapper(frame, history)
                packed.append(rgb)
            actual = list(
                sequence_frames(model, (f.split(CHANNELS, 1) for f in frames))
            )
            torch.testing.assert_close(actual, packed, rtol=0, atol=0)
            with self.assertRaises(FloatingPointError):
                list(sequence_frames(model, []))

    def test_matched_extensions(self):
        base = {
            "compact": True,
            "recall": True,
            "fast_context": True,
            "energy": True,
            "scale_side": 8,
        }
        for options in (
            {"dye": True, "correspondence": "moments"},
            {"dye": True, "native_outer": True, "thin": "outer"},
            {"dye": True, "full_grid": True},
        ):
            model = Surf(**base)
            before = torch.get_rng_state()
            model.configure(matched=True, **options)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            reload = Surf(**base, **options)
            reload.load_state_dict(model.state_dict())
            self.assertEqual(model.config, reload.config)

    def test_asset_filter(self):
        from temporal_denoiser.scripts.prepare_paired_clips import SPLIT
        from rill.datasets.luminous import expanded, IDS
        from rill.datasets.rigid_clips import SOURCES

        retired = json.loads(Path("src/rendering/training_exclusions.json").read_text())
        self.assertEqual(len(retired), 67)
        original = json.loads(
            Path("temporal_denoiser/runs/long01/split.json").read_text()
        )
        active = json.loads(SPLIT.read_text())
        extended = expanded()
        for part in ("train", "validation"):
            kept = [n for n in original[part] if n not in retired]
            self.assertEqual(active[part], kept)
            self.assertEqual(
                extended[part], kept + (list(IDS) if part == "train" else [])
            )
            self.assertTrue(all(f"train_v2_{i:03d}" in kept for i in SOURCES[part]))
        m = json.loads(Path("rill/results/dataset_manifest.json").read_text())
        for path in m["assets_sha256"]:
            if path.startswith("assets/train_meshes/"):
                self.assertEqual(path, "assets/train_meshes/spot.obj")
            if path.startswith("assets/scenes/"):
                self.assertIn(
                    path.split("/")[2],
                    {"car2", "spaceship", "veach-ajar", "volumetric-caustic"},
                )

    def test_inventory(self):
        m = json.loads(Path("rill/results/dataset_manifest.json").read_text())
        self.assertEqual(
            [len(m[k]) for k in ("main", "facets", "rigid", "test")], [225, 20, 16, 16]
        )
        split = json.loads(Path("rill/luminous_split.json").read_text())
        for part in ("train", "validation"):
            self.assertEqual(
                [x["name"] for x in m["main"] if x["split"] == part], split[part]
            )
        self.assertFalse(set(split["train"]) & set(split["validation"]))
        self.assertTrue(all(x["source"] in split[x["split"]] for x in m["rigid"]))
        self.assertEqual(
            [x["name"][:2] for x in m["test"] if x["motion_version"] == 2],
            ["03", "04", "08", "09", "10", "11", "12"],
        )
