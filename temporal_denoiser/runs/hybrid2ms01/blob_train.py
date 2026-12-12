"""Compare direct and soft Gaussian RGB targets with identical clips and initialization."""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.runs.hybrid2ms01.full_native_train import (
    BATCH,
    jobs,
    validate,
    window,
)
from temporal_denoiser.runs.hybrid2ms01.model import load_model, make_model
from temporal_denoiser.runs.hybrid2ms01.reflections import pack, training_coefficients
from temporal_denoiser.runs.hybrid2ms01.temporal_detail import light_steps, objective
from temporal_denoiser.runs.hybrid2ms01.train import PASS_CHANNELS, RUN, SPLIT, snapshot

STEPS = 396
KEYS = ("compact_point", "compact_blob10")


@torch.no_grad()
def anchor_sequence(base, inputs):
    flat = inputs.flatten(0, 1)
    state = base.empty_state(flat[:, 0])
    anchors, scales = [], []
    for frame in flat.unbind(1):
        rgb, state = base(*frame.split(PASS_CHANNELS, 1), state)
        anchors.append(rgb)
        scales.append(frame_scale(state[:, :3]).clamp_min(1.0e-8))
    return torch.stack(anchors, 1).flatten(0, 1), torch.stack(scales, 1).flatten(0, 1)


def train(split):
    torch.manual_seed(12741)
    base = load_model(RUN / "memory_phase4_compact_792.pt", half=True)
    models = {k: make_model(k).cuda() for k in KEYS}
    for model in models.values():
        model.base.load_state_dict(
            load_model(RUN / "memory_phase4_compact_792.pt", "cpu").state_dict()
        )
    models["compact_blob10"].pixel.load_state_dict(
        models["compact_point"].pixel.state_dict()
    )
    opts = {
        k: torch.optim.AdamW((p for p in m.parameters() if p.requires_grad), lr=0.001)
        for k, m in models.items()
    }
    coefs = (
        *training_coefficients(),
        torch.tensor([1.8, 5.6, 1.3, 4, 0.65], device="cuda"),
    )
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(4) as readers:
        for i in range(1, STEPS + 1):
            torch.manual_seed(17200 + i)
            rng = np.random.default_rng(41377 + i)
            # Sample fresh crop windows on a different sweep of the archived clips.
            items = list(readers.map(window, jobs(split, i + 1980)))
            for opt in opts.values():
                opt.zero_grad(set_to_none=True)
                opt.param_groups[0]["lr"] = 0.001 * (
                    0.2 + 0.8 * (1 + math.cos(math.pi * (i - 1) / STEPS)) / 2
                )
            for start in range(0, BATCH, 2):
                inputs, ref = pack(items[start : start + 2])
                light_steps(inputs, ref, rng)
                anc, scale = anchor_sequence(base, inputs)
                frame = inputs.flatten(0, 2).split(PASS_CHANNELS, 1)
                target = (
                    ref[:, None]
                    .expand(-1, inputs.shape[1], -1, -1, -1, -1)
                    .flatten(0, 2)
                )
                for k, model in models.items():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred, logits = model.reconstruct(frame, anc, scale)
                    pred = pred.unflatten(0, inputs.shape[:3])
                    loss = torch.vmap(objective, in_dims=(0, 0, 0, None, None, None))(
                        pred, inputs, ref, *coefs
                    ).mean()
                    if model.blob:
                        loss = loss + 0.13 * model.categorical_loss(
                            logits, anc, scale, target
                        )
                    (loss * len(inputs) / BATCH).backward()
                    del pred, logits, loss
            for k, model in models.items():
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad),
                    1,
                    error_if_nonfinite=True,
                )
                opts[k].step()
                if i in (132, 264, STEPS):
                    snapshot(model, RUN / f"memory_{k}_{i}.pt", i)
            if i == 1 or i % 66 == 0:
                print("RGB head training", i, "of", STEPS, flush=True)
    stats = {
        "steps": STEPS,
        "clips_per_head": BATCH * STEPS,
        "elapsed_s": time.perf_counter() - started,
        "parameters": {
            k: sum(p.numel() for p in m.parameters() if p.requires_grad)
            for k, m in models.items()
        },
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    (RUN / "blob_training_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validate", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.26)
    split = json.loads(SPLIT.read_text())
    if args.validate:
        for k in KEYS:
            validate(split, (132, 264, STEPS), k, "blob_validation.json")
    else:
        train(split)
