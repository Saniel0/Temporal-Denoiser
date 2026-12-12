"""Rebuild the two established DaND suites after replacing test captures."""

import argparse
import json
import tempfile
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw

from rill.datasets.rebuild_tests import RENDER
from rill.playback import sha
from scripts import generate_visuals as standard
from src.data.dataset import albedo_guide_version, capture_signature, load_sequence_npz
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb
from src.video_paths import DAND
from temporal_denoiser.runs.hybrid2ms01 import comparison_videos as hybrid
from temporal_denoiser.scripts.preview_stage4 import encode, video_label_font

CACHE = Path("results/cache")
LOG = CACHE / "refreshed_videos"


def check(path, labels, images, exposure):
    reader = ff.read_frames(str(path), input_params=["-threads", "3"])
    count = 0
    worst = 0.0
    title = Image.new("RGB", (512, 30), (22, 23, 24))
    strips = []
    for label in labels:
        strip = title.copy()
        ImageDraw.Draw(strip).text((10, 4), label, font=video_label_font())
        strips.append(np.asarray(strip))
    try:
        meta = next(reader)
        if meta["size"] != (2560, 1084) or abs(meta["fps"] - 24) > 0.001:
            raise ValueError(meta)
        for t, raw in enumerate(reader):
            count += 1
            if t not in (0, 40, 79, 119):
                continue
            decoded = np.frombuffer(raw, "u1").reshape(1084, 2560, 3)
            for i, arr in enumerate(images):
                x = i % 5 * 512
                y = i // 5 * 542
                text = strips[i].mean(2) > 135
                if (
                    np.abs(
                        decoded[y : y + 30, x : x + 512][text].astype("f4")
                        - strips[i][text]
                    ).mean()
                    > 18
                ):
                    raise ValueError((path, labels[i], t))
                original = np.rint(255 * hdr_to_srgb(arr[t].astype("f4"), exposure))
                # 4:2:0 keeps luma at full resolution and shares chroma over
                # each 2x2 block. Isolated colored rays are the hardest case.
                diff = decoded[y + 30 : y + 542, x : x + 512].astype("f4") - original
                yerr = abs(
                    diff[..., 0] * 0.299 + diff[..., 1] * 0.587 + diff[..., 2] * 0.114
                ).mean()
                rgb2 = abs(diff.reshape(256, 2, 256, 2, 3).mean((1, 3))).mean()
                worst = max(worst, float(yerr), float(rgb2))
                if yerr > 8 or rgb2 > 12:
                    raise ValueError((path, labels[i], t, yerr, rgb2))
        if count != 120 or worst > 12:
            raise ValueError((path, count, worst))
    finally:
        reader.close()
    return worst


def save_figure_frames(scene, images, exposure):
    """Retain two HDR frames for the image and temporal-error figures."""
    labels = (
        "input",
        "asvgf",
        "oidn",
        "relax",
        "nppd",
        "optix",
        "rr",
        "dand",
        "fast",
        "reference",
    )
    frames = {key: a[47:49] for key, a in zip(labels, images, strict=True)}
    path = LOG / f"{scene.stem}_4spp.npz"
    with tempfile.NamedTemporaryFile(dir=LOG, delete=False) as f:
        np.savez(f, **frames, exposure=[exposure], source=capture_signature(scene))
    Path(f.name).replace(path)


def figures():
    methods = [
        ("input", "Input"),
        ("oidn", "OIDN-High"),
        ("relax", "NRD ReLAX"),
        ("nppd", "NPPD-Small"),
        ("optix", "OptiX Temporal"),
        ("rr", "DLSS 4.5 RR"),
        ("dand", "DaND"),
        ("reference", "Reference"),
    ]
    for ids, name, title in [
        ((8,), "hard_phenomena", "Subsurface scattering"),
        ((11, 12), "hair_and_face", "Moving hair and procedural portrait"),
    ]:
        caches = []
        for i in ids:
            (scene,) = Path("data/test").glob(f"{i:02d}_*.npz")
            cache = LOG / f"{scene.stem}_4spp.npz"
            with np.load(cache) as data:
                if data["source"].item() != capture_signature(scene):
                    raise ValueError(f"Stale figure frames for {scene}")
            caches.append(cache)
        standard._render_crop_sheet(
            caches,
            Path("results/figures") / f"crops_{name}.png",
            f"{title} · 4 spp · frame 48 · display RGB and HDR-FLIP",
            show_methods=methods,
        )


def render(num, spp):
    (scene,) = Path("data/test").glob(f"{num:02d}_*.npz")
    meta = json.loads(scene.with_suffix(".json").read_text())
    if meta["motion_version"] != 2 or meta["reference_spp"] != 1024:
        raise ValueError(scene)
    key = f"{scene.stem}_{spp}spp"
    outputs = [DAND / (key + ".mp4"), hybrid.DEST / (key + ".mp4")]
    signature = capture_signature(scene)
    LOG.mkdir(exist_ok=True, parents=True)
    tag = LOG / (key + ".json")
    if tag.is_file():
        record = json.loads(tag.read_text())
        need_frames = (
            spp == 4 and num in (8, 11, 12) and not (LOG / f"{key}.npz").exists()
        )
        if (
            not need_frames
            and record["source"] == signature
            and all(
                p.is_file() and sha(p) == h
                for p, h in zip(outputs, record["sha256"], strict=True)
            )
        ):
            print("Already verified", key, flush=True)
            return
    print("Rendering", key, flush=True)
    labels = standard._panel_labels(
        spp, meta["reference_spp"], meta.get("reference_sampler")
    )
    seq = load_sequence_npz(scene, spp=spp)
    exposure = auto_exposure_for_reference(seq["reference"])
    with np.load(scene) as a:
        version = albedo_guide_version(a)
        if "comparison_exposure" in a:
            exposure = float(a["comparison_exposure"].item())
    images = standard.comparison_images(scene, spp, seq, CACHE, version)
    if spp == 4 and num in (8, 11, 12):
        save_figure_frames(scene, images, exposure)
    print("All methods", key, flush=True)
    hybrid.DEST.mkdir(exist_ok=True, parents=True)
    DAND.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=DAND) as folder:
        a, b = Path(folder) / "standard.mp4", Path(folder) / "hybrid.mp4"
        encode(a, list(zip(labels, images, strict=True)), exposure, crf=13, columns=5)
        worst = check(a, labels, images, exposure)
        del images
        print("Verified standard", key, worst, flush=True)
        selected = json.loads((hybrid.RUN / "selected_memory.json").read_text())[
            "selected"
        ]
        models = (
            hybrid.load_model(hybrid.RUN / f"memory_{selected}.pt", half=True),
            standard.Stage4Denoiser(
                "temporal_denoiser/runs/precision01/fp16.pt", "cuda"
            ).model,
        )
        names = (
            "NRD ReLAX",
            selected,
            "DaND (final FP16)",
            "Reference   |   1,024 spp",
        )
        hybrid.render(
            b,
            scene,
            spp,
            seq["reference"],
            seq["samples_4spp"],
            [seq[k] for k in hybrid.GUIDES],
            auto_exposure_for_reference(seq["reference"]),
            models,
            hybrid.titles(names, spp),
        )
        if capture_signature(scene) != signature:
            raise ValueError("Source changed during playback render")
        hashes = [sha(a), sha(b)]
        a.replace(outputs[0])
        b.replace(outputs[1])
        tmp = tag.with_suffix(".partial")
        tmp.write_text(
            json.dumps(
                {
                    "scene": scene.stem,
                    "spp": spp,
                    "source": signature,
                    "sha256": hashes,
                    "largest_panel_mae_u8": worst,
                },
                indent=2,
            )
            + "\n"
        )
        tmp.replace(tag)
        print("Published both", key, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scenes", type=int, nargs="+", choices=RENDER, default=sorted(RENDER)
    )
    p.add_argument("--spps", type=int, nargs="+", choices=(1, 4), default=(1, 4))
    args = p.parse_args()
    for scene in args.scenes:
        for spp in args.spps:
            render(scene, spp)
