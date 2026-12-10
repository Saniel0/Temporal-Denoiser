"""Train a causal denoiser from native-precision, read-only renders held in RAM."""

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.data.training_clips import crop_clip, load_fields, preload, split_sequences


def validation_set(paths, size, extended=False):
    def make_pair(item):
        i, path = item
        seq = load_fields(path)
        # Match both SPP inputs on exactly the same part of the animation.
        clips = [
            crop_clip(seq, 8, size, np.random.default_rng(907 + i), False, spp)
            for spp in (1, 4)
        ]
        if extended:
            clips.extend(
                crop_clip(seq, 16, 192, np.random.default_rng(6103 + i), False, spp)
                for spp in (1, 4)
            )
        return clips

    with ThreadPoolExecutor(8) as pool:
        return [clip for pair in pool.map(make_pair, enumerate(paths)) for clip in pair]


def atomic_save(payload, path):
    temporary = path.with_suffix(".partial")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train_rtx3090"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--crop", type=int, default=96)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=402)
    parser.add_argument("--validate-every", type=int, default=300)
    parser.add_argument("--extended-validation", action="store_true")
    parser.add_argument("--clip-workers", type=int, default=6)
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--resume", action="store_true")
    init.add_argument(
        "--initialize", type=Path, help="Fine-tune a selected model in a new run."
    )
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    if (args.run / "split.json").exists() and not args.resume:
        raise ValueError("Choose a new run directory or pass --resume")
    config = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k != "resume"
    }
    config_path = args.run / "config.json"
    if args.resume and config_path.exists():
        prior = json.loads(config_path.read_text())
        for key in (
            "seed",
            "batch",
            "frames",
            "crop",
            "lr",
            "steps",
            "extended_validation",
        ):
            if config[key] != prior[key]:
                raise ValueError(f"Resume requires the original {key}={prior[key]}")
    else:
        config_path.write_text(json.dumps(config, indent=2))
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")
    train, val = split_sequences(args.data)
    manifest = dict(train=[p.stem for p in train], validation=[p.stem for p in val])
    if args.resume and json.loads((args.run / "split.json").read_text()) != manifest:
        raise ValueError("Dataset split changed since the checkpoint")
    (args.run / "split.json").write_text(json.dumps(manifest, indent=2))
    print("Preparing fixed validation clips", len(val), flush=True)
    fixed = validation_set(val, 128, args.extended_validation)
    print("Preloading training sequences", len(train), flush=True)
    cache = preload(train)
    print(
        "Resident training members GiB",
        sum(a.nbytes for s in cache for a in s.values()) / 2**30,
        flush=True,
    )

    from temporal_denoiser.model.temporal_filter import TemporalFilter, model_from_checkpoint
    from temporal_denoiser.model.training_loss import run_clip

    first, best = 1, math.inf
    source = args.run / "last.ckpt" if args.resume else args.initialize
    state = (
        torch.load(source, map_location="cpu", weights_only=True) if source else None
    )
    model = model_from_checkpoint(state) if state else TemporalFilter()
    model.to(device="cuda", memory_format=torch.channels_last)
    # Transfer learning uses the clean-guide prior as a spatial expert. The recurrent gates
    # and routing layers train at full rate. The spatial branch adapts conservatively.
    groups = [
        {
            "params": [
                p for k, p in model.named_parameters() if not k.startswith("prior.")
            ],
            "lr_factor": 1.0,
        }
    ]
    if model.prior is not None:
        groups.append({"params": list(model.prior.parameters()), "lr_factor": 0.02})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.0001)
    if args.resume:
        opt.load_state_dict(state["optimizer"])
        first, best = state["step"] + 1, state["best"]
    print("Parameters", sum(p.numel() for p in model.parameters()), flush=True)

    def one_clip(item):
        i, seq_id = item
        rng = np.random.default_rng([args.seed, i])
        return crop_clip(cache[seq_id], args.frames, args.crop, rng)

    def batch(step, workers):
        offset = (step - 1) * args.batch
        items = []
        for i in range(offset, offset + args.batch):
            epoch, index = divmod(i, len(cache))
            order = np.random.default_rng([epoch, args.seed]).permutation(len(cache))
            items.append((i, order[index]))
        if args.clip_workers == 1:
            rng = np.random.default_rng([args.seed, step])
            clips = [
                crop_clip(cache[idx], args.frames, args.crop, rng) for _, idx in items
            ]
        else:
            clips = list(workers.map(one_clip, items))
        return torch.from_numpy(np.stack(clips)).pin_memory()

    @torch.no_grad()
    def validate():
        model.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vals = []
            for start in range(0, len(fixed), 2):
                pack = torch.from_numpy(np.stack(fixed[start : start + 2])).cuda()
                vals.append(run_clip(model, pack).item())
        model.train()
        return sum(vals) / len(vals)

    if first == 1:
        print("Initial validation loss", validate(), flush=True)
    start_time = time.monotonic()
    n_workers = min(args.clip_workers, args.batch, os.cpu_count() or 1)
    with ThreadPoolExecutor(n_workers) as workers, ThreadPoolExecutor(1) as pool:
        pending = pool.submit(batch, first, workers)
        loss_sum, count = 0.0, 0
        for step in range(first, args.steps + 1):
            pack = pending.result().to("cuda", non_blocking=True)
            if step < args.steps:
                pending = pool.submit(batch, step + 1, workers)
            phase = (step - 1) / max(args.steps - 1, 1)
            lr = (
                args.lr
                * min(1.0, step / 40)
                * (0.08 + 0.92 * (1 + math.cos(math.pi * phase)) / 2)
            )
            for group in opt.param_groups:
                group["lr"] = lr * group.get("lr_factor", 1.0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = run_clip(model, pack)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            loss_sum += loss.detach().item()
            count += 1
            if step % 50 == 0 or step == first:
                print(
                    f"step={step} loss={loss_sum / count:.6f} lr={lr:.6g} "
                    f"seconds={time.monotonic() - start_time:.1f} "
                    f"peak_gpu_GiB={torch.cuda.max_memory_allocated() / 2**30:.2f}",
                    flush=True,
                )
                loss_sum, count = 0.0, 0
            if step % args.validate_every == 0 or step == args.steps:
                score = validate()
                if not math.isfinite(score):
                    raise ValueError("Non-finite validation loss")
                if score < best:
                    best = score
                    atomic_save(
                        dict(
                            model=model.state_dict(),
                            with_prior=model.prior is not None,
                            step=step,
                            validation=best,
                        ),
                        args.run / "best.ckpt",
                    )
                atomic_save(
                    dict(
                        model=model.state_dict(),
                        with_prior=model.prior is not None,
                        optimizer=opt.state_dict(),
                        step=step,
                        best=best,
                    ),
                    args.run / "last.ckpt",
                )
                print(
                    f"validation step={step} loss={score:.6f} best={best:.6f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
