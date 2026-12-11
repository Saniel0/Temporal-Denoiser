"""Verify the comparison denoisers on synthetic invariants and a rendered sequence."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from src.baselines import (
    ASVGFDenoiser,
    NPPDDenoiser,
    OIDNDenoiser,
    SVGFDenoiser,
    SpatialAtrousDenoiser,
    TemporalOIDNDenoiser,
)
from src.baselines.nrd_relax import NRDRelaxDenoiser
from src.data.dataset import load_sequence_npz
from src.metrics.evaluator import SequenceEvaluator, auto_exposure_for_reference


def check_spatial_filter(device="cpu"):
    model = SpatialAtrousDenoiser(device=device)
    colors = np.random.default_rng(42).random((3, 9, 17, 3), dtype=np.float32)
    seq = dict(color=colors, normal=np.zeros_like(colors), albedo=np.zeros_like(colors),
               depth=np.full(colors.shape[:3], 1e4, np.float32))
    result = model.denoise_sequence(seq)
    alone = model.denoise_sequence({k: v[1:2] for k, v in seq.items()})
    np.testing.assert_array_equal(result[1], alone[0])
    # Distinct constant colors on a zero-normal sky and a surface must survive the boundary.
    seq["color"][:] = [1, 0.25, 16]
    seq["color"][:, :, :8] = [0, 3, 0.5]
    seq["normal"][:, :, :8, 2] = 1
    seq["depth"][:, :, :8] = 2
    np.testing.assert_allclose(model.denoise_sequence(seq), seq["color"], rtol=2e-5, atol=1e-6)


def check_nrd_relax():
    # Odd dimensions exercise readback pitch. Alternate a diffuse guide with
    # zero-albedo material, using the same incident light on both surfaces.
    t, h, w = 5, 65, 91
    shape = (t, h, w)
    albedo = np.full((*shape, 3), 0.5, dtype=np.float32)
    albedo[:, :, w // 2:] = 0
    factor = np.where(albedo > 0, 0.02 + 0.98 * albedo, 1)
    target = np.array([0.25, 1.5, 4], dtype=np.float32) * factor
    normals = np.zeros_like(target)
    normals[..., 2] = -1
    seq = dict(color=target, albedo=albedo, normal=normals, depth=np.full(shape, 3, np.float32),
               roughness=np.ones(shape, np.float32), instance_id=np.ones(shape, np.int32),
               c2w=np.tile(np.eye(4, dtype=np.float32), (t, 1, 1)), x_fov=55,
               motion_vectors=np.zeros((*shape, 2), np.float32))
    relax = NRDRelaxDenoiser()
    np.testing.assert_allclose(relax.denoise_sequence(seq), target, rtol=0.01, atol=0.005)

    rng = np.random.default_rng(42)
    seq["color"] = target * rng.uniform(0.2, 1.8, (*shape, 1)).astype(np.float32)
    seq["instance_id"][:, :, :8] = 0
    out = relax.denoise_sequence(seq)
    np.testing.assert_array_equal(out[:, :, :8], seq["color"][:, :, :8])
    assert np.abs(out - target).mean() < np.abs(seq["color"] - target).mean()
    # The last frame sees a different history if submitted as a new sequence.
    last = {key: value[-1:] if isinstance(value, np.ndarray) else value for key, value in seq.items()}
    assert np.abs(out[-1] - relax.denoise_sequence(last)[0]).mean() > 0.001


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", type=Path, default=Path("data/test/01_indirect_gi_interior.npz"))
    parser.add_argument("--spp", type=int, default=4)
    parser.add_argument("--nrd-only", action="store_true", help="Verify the optional Vulkan RELAX backend")
    args = parser.parse_args()
    if args.nrd_only:
        check_nrd_relax()
        print("PASS: NRD RELAX HDR, background, pitch and temporal history checks")
        return
    check_spatial_filter()

    seq = load_sequence_npz(args.seq, spp=args.spp)
    ref = seq["reference"]
    exp = auto_exposure_for_reference(ref)
    ev = SequenceEvaluator(fvvdp_device="cpu")

    denoisers = [
        OIDNDenoiser(quality="high"),
        OIDNDenoiser(quality="fast"),
        SVGFDenoiser(),
        ASVGFDenoiser(),
        TemporalOIDNDenoiser(quality="high"),
        NPPDDenoiser(variant="small_4_spp" if args.spp >= 4 else "small_2_spp"),
        NPPDDenoiser(variant="large_8_spp"),
    ]

    noisy_m = ev.evaluate(seq["color"], ref, seq["motion_vectors"], seq["disocclusion"], exposure=exp, flip_stride=4)
    print(f"Noisy ({args.spp} spp): HDR-FLIP={noisy_m['HDR-FLIP']:.4f}, FovVideoVDP={noisy_m['FovVideoVDP']:.3f}, PSNR={noisy_m['PSNR']:.2f}")

    ref_mean = float(np.mean(ref))
    for d in denoisers:
        out, ms = d.denoise_timed(seq)
        assert np.all(np.isfinite(out)), f"{d.name} produced NaN/Inf!"
        mean_ratio = float(np.mean(out)) / max(ref_mean, 1e-6)
        m = ev.evaluate(out, ref, seq["motion_vectors"], seq["disocclusion"], exposure=exp, flip_stride=4)
        print(
            f"{d.name:16s} | {ms:6.1f} ms/f | mean_ratio={mean_ratio:.3f} | "
            f"HDR-FLIP={m['HDR-FLIP']:.4f} | FovVideoVDP={m['FovVideoVDP']:.3f} | "
            f"tWarp_gt={m['tWarp_gt']:.4f} | tFlicker={m['tFlicker']:.4f} | PSNR={m['PSNR']:.2f}"
        )
        assert 0.65 <= mean_ratio <= 1.35, f"{d.name} mean luminance ratio suspicious: {mean_ratio:.3f}"
        assert m["HDR-FLIP"] < noisy_m["HDR-FLIP"], f"{d.name} failed to improve HDR-FLIP!"

    print("PASS: All 6 baselines verified cleanly!")


if __name__ == "__main__":
    main()
