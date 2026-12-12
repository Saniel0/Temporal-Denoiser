"""Generate scaled procedural + real-asset training datasets (RTX 3090 & Apple M4)."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
import sys

import drjit as dr

from src.rendering.renderer import ensure_mitsuba_variant, render_and_save_sequence
from src.rendering.train_generator import TRAIN_ARCHETYPES, build_random_training_scene


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--prefix", type=str, default="train_v2")
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--num-seqs", type=int, default=32)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--ref-spp", type=int, default=256)
    parser.add_argument("--seed-offset", type=int, default=70000)
    parser.add_argument("--motion-version", type=int, choices=(1, 2), default=2,
                        help="Use 1 only when replaying pre-repair captures")
    parser.add_argument("--reference-sampler", choices=("multijitter", "sensor"), default="multijitter",
                        help="Use sensor for the historical generator's default sampling path")
    parser.add_argument("--include-8spp", action="store_true")
    parser.add_argument("--save-8spp-samples", action="store_true", help="Store all 8 independent 1-spp buffers per frame")
    parser.add_argument("--include-4spp-qmc", action="store_true", help="Store an extra correlated 4-spp QMC pass per frame")
    parser.add_argument("--archetype", type=str, default=None, choices=TRAIN_ARCHETYPES)
    parser.add_argument(
        "--max-seqs-per-run",
        type=int,
        default=0,
        help="Cleanly flush writes and exit(42) after N new renders so supervisor can recycle Dr.Jit/OptiX state",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    variant = ensure_mitsuba_variant()
    print(f"Generating training sequences using Mitsuba variant: {variant}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    exclusions = json.loads((Path(__file__).resolve().parents[1] / "src/rendering/training_exclusions.json").read_text())
    indices = [
        args.start_idx + i
        for i in range(args.num_seqs)
        if (args.start_idx + i) % max(1, args.num_shards) == args.shard_id
        and f"{args.prefix}_{args.start_idx + i:03d}" not in exclusions
    ]
    pending = []
    rendered_count = 0
    more_remaining = False
    with ThreadPoolExecutor(max_workers=2) as io_pool:
        for pos, idx in enumerate(indices, start=1):
            name = f"{args.prefix}_{idx:03d}"
            npz_file = args.out_dir / f"{name}.npz"
            if npz_file.exists() and not args.overwrite:
                print(f"[{pos}/{len(indices)}] Skipping {name} (already exists)")
                continue
            seed = args.seed_offset + idx * 173
            arch = args.archetype or TRAIN_ARCHETYPES[idx % len(TRAIN_ARCHETYPES)]
            print(f"[{pos}/{len(indices)}] Rendering {name} (archetype={arch}, seed={seed})...")
            sc, upd, rough_ov, meta = build_random_training_scene(
                seed=seed,
                width=args.width,
                height=args.height,
                num_frames=args.frames,
                archetype=arch,
                motion_version=args.motion_version,
            )
            # The imported production scene builder returns a camera-only
            # dictionary. Record the chosen replay version on that path too.
            meta["motion_version"] = args.motion_version
            meta["reference_sampler"] = args.reference_sampler
            meta["ray_seed"] = seed + 7
            custom_prev_pos_fn = meta.pop("custom_prev_pos_fn", None)
            fut = render_and_save_sequence(
                output_dir=args.out_dir,
                name=name,
                scene=sc,
                width=args.width,
                height=args.height,
                num_frames=args.frames,
                reference_spp=args.ref_spp,
                update_fn=upd,
                custom_prev_pos_fn=custom_prev_pos_fn,
                roughness_overrides=rough_ov,
                base_seed=seed + 7,
                include_8spp=args.include_8spp,
                save_8spp_samples=args.save_8spp_samples,
                include_4spp_qmc=args.include_4spp_qmc,
                qmc_reference=args.reference_sampler == "multijitter",
                extra_meta=meta,
                async_executor=io_pool,
            )
            pending.append((name, fut))

            still_pending = []
            for p_name, p_fut in pending:
                if p_fut.done():
                    path = p_fut.result()
                    print(f"  Saved async -> {path} ({path.stat().st_size / (1024*1024):.1f} MB)")
                else:
                    still_pending.append((p_name, p_fut))
            pending = still_pending

            del sc, upd, custom_prev_pos_fn, rough_ov, meta
            gc.collect()
            dr.sync_thread()
            dr.flush_malloc_cache()

            rendered_count += 1
            if args.max_seqs_per_run > 0 and rendered_count >= args.max_seqs_per_run:
                for rem_idx in indices[pos:]:
                    rem_file = args.out_dir / f"{args.prefix}_{rem_idx:03d}.npz"
                    if args.overwrite or not rem_file.exists():
                        more_remaining = True
                        break
                if more_remaining:
                    break

        for name, fut in pending:
            path = fut.result()
            print(f"  Saved async -> {path} ({path.stat().st_size / (1024*1024):.1f} MB)")

    if more_remaining:
        print(f"[shard {args.shard_id}] Recycled cleanly after {rendered_count} sequences (exit 42)")
        sys.exit(42)
    print(f"[shard {args.shard_id}] All assigned sequences complete.")


if __name__ == "__main__":
    main()
