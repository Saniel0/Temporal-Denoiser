"""Time the repository's NPPD-Small, native NGX RR and fast02 on matched resident 1080p inputs."""

import argparse
import csv
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F

from src.baselines.dlss_rr import _archive_frame, _projection
from src.baselines.nppd_wrapper import NPPDDenoiser, _world_normals_to_nppd_camera
from temporal_denoiser.runs.fast02.native_baseline_inputs import LENGTH, STARTS
from temporal_denoiser.runs.fp16_speed01.compare_videos import HEIGHT, SCENES, WIDTH
from temporal_denoiser.scripts.tensorrt_stage4 import TensorRTFrame

PASSES = 3


class Window:
    def __init__(self, directory, scene, window, spp):
        clip = directory / scene
        offset = LENGTH * window
        self.native = np.load(directory / (scene + ".npy"), mmap_mode="r")[
            STARTS[window] : STARTS[window] + LENGTH
        ]

        def field(name):
            return np.load(clip / (name + ".npy"), mmap_mode="r")[
                offset : offset + LENGTH
            ]

        self.rays = field("rays")[:, :spp]
        self.color = self.rays.mean(1, dtype="f4")
        self.spp = spp
        self.seq = {
            "color": self.color,
            "albedo": self.native[..., 3:6],
            "normal": self.native[..., 6:9],
            "depth": self.native[..., 9],
            "roughness": self.native[..., 10],
            "motion_vectors": self.native[..., 11:13],
            "position": field("position"),
            "instance_id": field("instance_id"),
            "c2w": field("c2w"),
        }
        self.projection = _projection(float(np.load(clip / "x_fov.npy")), WIDTH, HEIGHT)

    def prepare_nppd(self, i):
        # The archive adapter transforms world normals and radial depth before model inference.
        seq = self.seq
        c2w, normals = seq["c2w"][i], seq["normal"][i]
        dist = np.linalg.norm(seq["position"][i] - c2w[:3, 3], axis=-1)
        valid = (np.linalg.norm(normals, axis=-1) > 1e-4) & (dist > 1e-4)
        depth = np.where(valid, np.log(1 + 1 / np.maximum(dist, 1e-4)), 0).astype("f4")

        def padded(chw):
            x = torch.from_numpy(np.ascontiguousarray(chw, dtype="f4")).cuda()[None]
            return F.pad(x, (0, (-WIDTH) % 32, 0, (-HEIGHT) % 32), mode="replicate")

        guides = [
            padded(x).unsqueeze(-1).expand(-1, -1, -1, -1, self.spp)
            for x in (
                depth[None],
                _world_normals_to_nppd_camera(normals, c2w),
                seq["albedo"][i].transpose(2, 0, 1),
            )
        ]
        rgb = torch.stack(
            [padded(sample.transpose(2, 0, 1)) for sample in self.rays[i]], dim=-1
        )
        motion = padded(seq["motion_vectors"][i, ..., ::-1].transpose(2, 0, 1))
        return (*guides, rgb, motion)

    def fast_frame(self, i):
        pixels = np.array(self.native[i], copy=True)
        pixels[..., :3] = self.color[i]
        return torch.from_numpy(pixels).cuda().permute(2, 0, 1).unsqueeze(0)


def pytorch_runs(frames, reset, evaluate):
    times = []
    for repeat in range(-1, PASSES):
        state = reset()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(frames) + 1)]
        events[0].record()
        for frame, event in zip(frames, events[1:]):
            output, state = evaluate(frame, state)
            event.record()
        events[-1].synchronize()
        if not (output.isfinite().all() and state.isfinite().all()):
            raise FloatingPointError("Non-finite model output or history")
        if repeat >= 0:
            times.append([a.elapsed_time(b) for a, b in itertools.pairwise(events)])
    return times


def benchmark(name, clip):
    if name == "DLSS-RR":
        import _dlss_rr

        with TemporaryDirectory(prefix="fast02-rr-") as logs:
            return _dlss_rr.benchmark_resident(
                LENGTH,
                HEIGHT,
                WIDTH,
                lambda i: _archive_frame(clip.seq, i, clip.projection),
                logs,
                PASSES,
            )
    if name == "fast02":
        model = TensorRTFrame(Path("results/cache/fast02/fast02.plan"))
        frames = [clip.fast_frame(i) for i in range(LENGTH)]
        return pytorch_runs(frames, lambda: model.initial_state(frames[0]), model)
    model = NPPDDenoiser(
        "small_2_spp" if clip.spp == 1 else "small_4_spp", device="cuda"
    )
    frames = [clip.prepare_nppd(i) for i in range(LENGTH)]
    h, w = frames[0][-1].shape[-2:]

    def reset():
        return torch.zeros((1, 38, h, w), device="cuda")

    def evaluate(frame, history):
        output, state = model.forward_frame(history, *frame)
        return output[:, :, :HEIGHT, :WIDTH].clamp_min(0), state

    with torch.autocast("cuda", enabled=name == "NPPD-Small-AMP", dtype=torch.float16):
        return pytorch_runs(frames, reset, evaluate)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("DLSS-RR", "NPPD-Small", "NPPD-Small-AMP", "fast02"),
        default=["DLSS-RR", "NPPD-Small", "NPPD-Small-AMP", "fast02"],
    )
    args = parser.parse_args()
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["scene", "spp", "model", "window_start", "pass", "frame", "gpu_ms"]
        )
        for scene in SCENES:
            for window, start in enumerate(STARTS):
                for spp in (1, 4):
                    clip = Window(args.directory, scene, window, spp)
                    for name in args.models:
                        torch.cuda.empty_cache()
                        rows = benchmark(name, clip)
                        if not np.isfinite(rows).all() or np.min(rows) <= 0:
                            raise ValueError(f"Invalid frame timings for {name}")
                        for repeat, ms in enumerate(rows):
                            for i, value in enumerate(ms):
                                writer.writerow(
                                    [scene, spp, name, start, repeat, start + i, value]
                                )
                        stream.flush()
                        print(
                            scene,
                            start,
                            spp,
                            name,
                            "steady median ms",
                            np.median(np.asarray(rows)[:, 4:]),
                            flush=True,
                        )


if __name__ == "__main__":
    main()
