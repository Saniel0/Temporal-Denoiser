"""Generate the test suite with 1,024-spp references (120 frames at 512 × 512)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.rendering.renderer import ensure_mitsuba_variant, render_and_save_sequence
from src.rendering.scenarios import SCENARIOS, build_scenario


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ensure_mitsuba_variant()
    names = args.only if args.only else list(SCENARIOS.keys())
    names = [n for i, n in enumerate(names) if i % max(1, args.num_shards) == args.shard_id]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pending = []
    with ThreadPoolExecutor(max_workers=4) as io_pool:
        for idx, name in enumerate(names, start=1):
            npz_file = args.out_dir / f"{name}.npz"
            if npz_file.exists() and not args.overwrite:
                print(f"[{idx}/{len(names)}] Skipping {name} (already exists)")
                continue
            print(f"[{idx}/{len(names)}] Rendering {name} ({args.frames} frames @ {args.width}x{args.height})...")
            scene, update_fn, rough_ov, meta = build_scenario(
                name, width=args.width, height=args.height, num_frames=args.frames
            )
            ref_spp = int(meta.pop("reference_spp"))
            custom_prev_pos_fn = meta.pop("custom_prev_pos_fn", None)
            global_idx = list(SCENARIOS.keys()).index(name) + 1
            fut = render_and_save_sequence(
                output_dir=args.out_dir,
                name=name,
                scene=scene,
                width=args.width,
                height=args.height,
                num_frames=args.frames,
                reference_spp=ref_spp,
                update_fn=update_fn,
                custom_prev_pos_fn=custom_prev_pos_fn,
                roughness_overrides=rough_ov,
                base_seed=1000 * global_idx + 42,
                include_8spp=True,
                extra_meta=meta,
                async_executor=io_pool,
                qmc_reference=True,
            )
            pending.append((name, fut))
        for name, fut in pending:
            path = fut.result()
            print(f"  Saved async -> {path} ({path.stat().st_size / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
