"""Verify all 6 baseline denoisers on a rendered sequence before full benchmarking."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from src.baselines import (
    ASVGFDenoiser,
    NPPDDenoiser,
    OIDNDenoiser,
    SVGFDenoiser,
    TemporalOIDNDenoiser,
)
from src.data.dataset import load_sequence_npz
from src.metrics.evaluator import SequenceEvaluator, auto_exposure_for_reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", type=Path, default=Path("data/test/01_indirect_gi_interior.npz"))
    parser.add_argument("--spp", type=int, default=4)
    args = parser.parse_args()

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
