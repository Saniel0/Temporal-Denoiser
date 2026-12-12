"""Fresh native 1-spp 1080p crops. Render one scene in RAM per invocation."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rill.evaluate import predict
from rill.model import load
from src.baselines.dlss_rr import DLSSRayReconstruction
from src.baselines.nrd_relax import NRDRelaxDenoiser
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
from src.rendering.renderer import (
    SequenceRenderer,
    ensure_mitsuba_variant,
    render_reference_frame,
)
from temporal_denoiser.runs.fp16_speed01.compare_videos import widescreen_scene

SCENES = {"15_lantern_alley": (740, 696), "16_midnight_medusae": (935, 455)}


def render_scene(name, chunks=32, split=False, paired=False):
    import drjit as dr

    ensure_mitsuba_variant()
    w, h = 1920, 1080
    scene, move, guides, meta = widescreen_scene(name)
    renderer = SequenceRenderer(scene, w, h, roughness_overrides=guides)
    start = 68
    seq = renderer.render_sequence(
        12,
        reference_spp=1,
        include_8spp=False,
        base_seed=meta["base_seed"] + 1000 * start,
        update_fn=lambda sc, params, t: move(sc, params, t + start),
    )
    draws = seq.pop("samples_4spp")
    seq["color"] = draws[:, 0].astype("f4")
    if paired:
        seq["second"] = draws[:, 1].astype("f4")
    del draws
    for field in ("albedo", "normal", "roughness"):
        seq[field] = seq[field].astype("f4")
    seq["x_fov"] = float(seq["x_fov"].item())
    # Cap per-launch ray count at 4 spp for the 1080p wavefront.
    reference = np.zeros((h, w, 3), "f4")
    if chunks < 1 or (split and chunks % 2):
        raise ValueError("A split reference requires two equal groups of samples")
    for chunk in range(chunks):
        if split and chunk == chunks // 2:
            first = reference / (chunks // 2)
            reference = np.zeros_like(reference)
        reference += render_reference_frame(
            scene, w, h, 4, meta["base_seed"] + 79999 + 97 * chunk, qmc_reference=True
        ).astype("f4")
    reference /= chunks // 2 if split else chunks
    dr.sync_thread()
    dr.flush_malloc_cache()
    print("Computed independent last-frame reference", flush=True)
    return seq, (first, reference) if split else reference


def main(args):
    seq, reference = render_scene(args.scene)
    exposure = auto_exposure_for_reference(reference[None])
    x, y = SCENES[args.scene]
    rows = len(args.weights) // 3
    canvas = Image.new("RGB", (1152, 408 * (rows + 1)), "#142029")
    title = ImageDraw.Draw(canvas)

    def put(index, name, rgb):
        assert np.isfinite(rgb).all()
        panel = np.rint(
            255 * hdr_to_srgb(rgb[y : y + 384, x : x + 384], exposure)
        ).astype("u1")
        u, v = index % 3 * 384, index // 3 * 408
        title.text((u + 8, v + 5), name, fill="white")
        canvas.paste(Image.fromarray(panel), (u, v + 24))
        print("Rendered", name, flush=True)

    put(3 * rows, "NRD ReLAX", NRDRelaxDenoiser().denoise_sequence(seq)[-1])
    put(3 * rows + 1, "DLSS RR", DLSSRayReconstruction().denoise_sequence(seq)[-1])
    put(3 * rows + 2, "Reference 128 spp", reference)
    # Render once and keep byte-identical controls across additional plates.
    for folder, *weights in [(args.out, *args.weights), *args.extra]:
        title.rectangle((0, 0, 1151, 408 * rows - 1), fill="#142029")
        for i, path in enumerate(weights):
            model = load(path, "cuda", True)
            put(
                i,
                "Rill " + path.stem.title(),
                predict(model, seq)[-1].permute(1, 2, 0).cpu().numpy(),
            )
        folder.mkdir(exist_ok=True, parents=True)
        canvas.save(folder / f"native{args.scene[:2]}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=SCENES)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument(
        "--extra",
        nargs=4,
        type=Path,
        default=[],
        action="append",
        metavar=("OUT", "MODEL1", "MODEL2", "MODEL3"),
    )
    args = p.parse_args()
    if len(args.weights) % 3 or (len(args.weights) != 3 and args.extra):
        p.error("Supply complete rows of three models. Use --extra only with one row.")
    main(args)
