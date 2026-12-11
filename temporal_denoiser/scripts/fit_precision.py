"""Fit groupwise eight-bit weights to training activations with GPTQ error feedback."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from temporal_denoiser.model.temporal_filter import model_from_checkpoint
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_paired_temporal import load_pair

GROUP = 64


def gram_hook(layer, inputs, gram):
    # Sample actual patches in the same channel/kernel order as Conv2d's weights.
    x = inputs[0]
    py, px = layer.padding
    kh, kw = layer.kernel_size
    sy, sx = layer.stride
    x = F.pad(x, (px, px, py, py)).unfold(2, kh, sy).unfold(3, kw, sx)
    h, w = x.shape[2:4]
    indices = torch.randperm(h * w, device=x.device)[:256]
    patches = x[0, :, indices // w, indices % w].permute(1, 0, 2, 3).flatten(1)
    gram.addmm_(patches.T, patches)


def training_grams(source):
    model = model_from_checkpoint(source).cuda().eval()
    grams, handles = {}, []
    for path, layer in model.named_modules():
        if not isinstance(layer, nn.Conv2d) or layer.weight.numel() < 65536:
            continue
        columns = layer.weight[0].numel()
        gram = torch.zeros(columns, columns, device="cuda")
        grams[f"{path}.weight"] = gram

        def hook(layer, inputs, gram=gram):
            gram_hook(layer, inputs, gram)

        handles.append(layer.register_forward_pre_hook(hook))

    selected = {}
    for name in sorted(json.loads(SPLIT.read_text())["train"]):
        arch = json.loads((Path("data/train_rtx3090") / f"{name}.json").read_text())[
            "archetype"
        ]
        clips = selected.setdefault(arch, [])
        if len(clips) < 2:
            clips.append(name)
    for clips in selected.values():
        for name in clips:
            for spp in (1, 4):
                frames, _ = load_pair(ROOT / "train" / f"{name}_0.npz", spp)
                state = model.initial_state(frames[:1, 0])
                for frame in frames[:1, :8].unbind(1):
                    _, state = model(frame, state)
    for handle in handles:
        handle.remove()
    return grams, selected


def feedback_pack(weight, upper, storage):
    # Quantize one input column and compensate its error in unprocessed columns.
    # Block the rank-one updates for efficient use of the GPU.
    flat = weight.cuda().flatten(1).contiguous()
    _rows, cols = flat.shape
    limit = 127 if storage == "int8" else 448
    dtype = torch.int8 if storage == "int8" else torch.float8_e4m3fn
    codes = torch.empty_like(flat, dtype=dtype)
    scales = []
    for start in range(0, cols, GROUP):
        end = min(start + GROUP, cols)
        block = flat[:, start:end].clone()
        maximum = block.abs().amax(dim=1, keepdim=True)
        scale = torch.where(maximum > 0, maximum / limit, 1)
        scales.append(scale)
        errors = torch.empty_like(block)
        for j in range(end - start):
            col = start + j
            value = block[:, j : j + 1]
            units = (value / scale).clamp(-limit, limit)
            code = (units.round() if storage == "int8" else units).to(dtype)
            codes[:, col : col + 1] = code
            error = (value - code.float() * scale) / upper[col, col]
            errors[:, j : j + 1] = error
            block[:, j:] -= error * upper[col, col:end]
        flat[:, end:] -= errors @ upper[start:end, end:]
    return codes.reshape_as(weight).cpu(), torch.cat(scales, dim=1).cpu()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("results/weights/temporal_finetuned.ckpt")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    formats = ("int8", "fp8")
    for fmt in formats:
        path = args.output / f"{fmt}_fit.pt"
        if path.exists():
            raise FileExistsError(path)
    torch.manual_seed(6147)
    source = torch.load(args.weights, map_location="cpu", weights_only=True)
    fingerprint = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    grams, clips = training_grams(source)
    packs = {
        fmt: {
            "precision_version": 1,
            "group_size": GROUP,
            "storage": fmt,
            "with_prior": source["with_prior"],
            "source_sha256": fingerprint,
            "model": {},
            "scales": {},
            "calibration_clips": clips,
        }
        for fmt in formats
    }
    for name, value in source["model"].items():
        if name not in grams:
            for pack in packs.values():
                pack["model"][name] = value.half()
            continue
        gram = grams.pop(name)
        gram.diagonal().add_(0.01 * gram.diagonal().mean().clamp_min(1e-8))
        inverse = torch.cholesky_inverse(torch.linalg.cholesky(gram))
        upper = torch.linalg.cholesky(inverse, upper=True)
        for fmt, pack in packs.items():
            codes, scales = feedback_pack(value, upper, fmt)
            pack["model"][name] = codes
            pack["scales"][name] = scales
    for fmt, pack in packs.items():
        path = args.output / f"{fmt}_fit.pt"
        with path.open("xb") as file:
            torch.save(pack, file)
        print(f"{path} {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
