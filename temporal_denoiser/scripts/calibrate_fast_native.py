"""Initialize a native, quarter-width spatial U-Net from the full DaND teacher."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.model.fast_native import CompactNativeFilter, CompactSpatialPrior
from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.scripts.calibrate_narrow_prior import choose_channels
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_fast_temporal import TEACHER, TEACHER_SHA, pack
from temporal_denoiser.scripts.train_paired_temporal import load_pair


def connections():
    # Names match the spatial prior's modules. Decoder skips use the same
    # post-pool channels that feed the following encoder block.
    inputs = {}
    source = "input"
    skips = [source]
    for i in range(5):
        prefix = f"encoder.{i}"
        inputs[prefix + ".0"] = [source]
        inputs[prefix + ".2"] = [prefix + ".0"]
        source = prefix + ".2"
        if i < 4:
            skips.append(source)
    for i, skip in enumerate(reversed(skips[:-1])):
        prefix = f"decoder.{i}"
        inputs[prefix + ".0"] = [source, skip]
        inputs[prefix + ".2"] = [prefix + ".0"]
        source = prefix + ".2"
    inputs["rgb"] = [source]
    return inputs


@torch.no_grad()
def project(teacher, student, training):
    edges = connections()
    sizes = {"input": 9, **{k: teacher.get_submodule(k).out_channels for k in edges}}
    importance = {k: torch.zeros(n) for k, n in sizes.items()}
    grams = {}
    hooks = []

    def collect(key, pooled):
        def hook(module, inputs, act):
            if pooled:
                act = F.max_pool2d(act, 2)
            samples = act.permute(0, 2, 3, 1).reshape(-1, act.shape[1])
            samples = samples[:: max(1, len(samples) // 1024)].float()
            gram = samples.T @ samples
            if key in grams:
                grams[key].add_(gram)
            else:
                grams[key] = gram

        return hook

    for key, sources in edges.items():
        weight = teacher.get_submodule(key).weight.detach().float().cpu()
        offset = 0
        for src in sources:
            width = sizes[src]
            importance[src] += (
                weight[:, offset : offset + width].square().sum((0, 2, 3))
            )
            offset += width
        if key != "rgb":
            group, idx, layer = key.split(".")
            act = teacher.get_submodule(f"{group}.{idx}.{int(layer) + 1}")
            hooks.append(
                act.register_forward_hook(
                    collect(key, group == "encoder" and int(idx) < 4 and layer == "2")
                )
            )
    for i, name in enumerate(training):
        frames, _ = load_pair(ROOT / "train" / f"{name}_{i % 2}.npz", (1, 4)[i % 2])
        frames = frames[0, ::3]
        teacher(
            frames[:, :3], frames[:, 3:6], frames[:, 6:9], frame_scale(frames[:, :3])
        )
    for hook in hooks:
        hook.remove()

    projections = {"input": torch.eye(9)}
    for key, sources in edges.items():
        full = teacher.get_submodule(key)
        small = student.get_submodule(key)
        chosen = list(range(full.out_channels))
        if small.out_channels == full.out_channels:
            projections[key] = torch.eye(full.out_channels)
        else:
            chosen, projections[key] = choose_channels(
                grams[key].double().cpu().numpy(),
                importance[key].sqrt()[None, :, None, None],
                count=small.out_channels,
            )
        basis = torch.block_diag(*(projections[k] for k in sources))
        weight = full.weight[chosen].float().cpu()
        small.weight.copy_(torch.einsum("ocij,kc->okij", weight, basis))
        small.bias.copy_(full.bias[chosen])


def calibrate(output, steps, compact_from=None):
    if output.exists():
        raise FileExistsError(output)
    if hashlib.sha256(TEACHER.read_bytes()).hexdigest() != TEACHER_SHA:
        raise ValueError("Unexpected DaND teacher")
    torch.manual_seed(4271)
    torch.set_num_threads(2)
    train = json.loads(SPLIT.read_text())["train"]
    rng = np.random.default_rng(4271)
    ids = list(map(str, rng.permutation(train)[:66]))
    teacher = Stage4Denoiser(TEACHER, "cuda").model.model.prior.float().eval()
    if compact_from:
        parent = torch.load(compact_from, weights_only=True, map_location="cpu")
        if (
            parent.get("architecture") != "fast_native_v1"
            or parent["teacher_sha256"] != TEACHER_SHA
        ):
            raise ValueError("Expected the native DaND student")
        native = Stage4Denoiser(compact_from, "cuda").model.model
        compact = CompactNativeFilter()
        with torch.no_grad():
            compact.retention.copy_(native.retention)
            compact.change_slope.copy_(native.change_slope)
        student = compact.prior
        project(native.prior.float(), student, ids)
    else:
        student = CompactSpatialPrior()
        project(teacher, student, ids)
    student.to(device="cuda", memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.0003)
    paths = [ROOT / "train" / f"{name}_{i}.npz" for name in train for i in (0, 1)]
    for step in range(steps):
        if step % len(paths) == 0:
            order = rng.permutation(len(paths))
        frames, _ = load_pair(
            paths[order[step % len(paths)]], int(rng.choice((1, 2, 4))), rng
        )
        t = rng.choice(frames.shape[1], 6, replace=False)
        a, b = frames[:, t].unbind(0)
        rgb = torch.lerp(a[:, :3], b[:, :3], float(rng.random() / 2))
        scale = frame_scale(rgb)
        with torch.no_grad():
            target = torch.log1p(teacher(rgb, a[:, 3:6], a[:, 6:9], scale) / scale)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = student(rgb, a[:, 3:6], a[:, 6:9], scale)
        error = (out / scale).log1p() - target
        loss = error.abs().mean() + 0.4 * (
            error.diff(dim=-1).abs().mean() + error.diff(dim=-2).abs().mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1, error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = 0.0003 * (
            0.25 + 0.75 * (1 + math.cos(math.pi * step / steps)) / 2
        )
        optimizer.step()
        if step % 100 == 0:
            print("spatial distillation", step, loss.item(), flush=True)
    with output.open("xb") as stream:
        metadata = {
            "prior": student.cpu().state_dict(),
            "teacher_sha256": TEACHER_SHA,
            "split_sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
            "calibration_ids": ids,
            "spatial_steps": steps,
        }
        if compact_from:
            metadata.pop("prior")
            metadata.update(
                pack(compact, 0),
                architecture="fast_native_compact_v1",
                native_source_sha256=hashlib.sha256(
                    compact_from.read_bytes()
                ).hexdigest(),
                parent_sha256=parent["parent_sha256"],
            )
        torch.save(metadata, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=528)
    parser.add_argument(
        "--compact-from",
        type=Path,
        help="Narrow the full-resolution layers of a trained native student",
    )
    args = parser.parse_args()
    calibrate(args.output, args.steps, args.compact_from)
