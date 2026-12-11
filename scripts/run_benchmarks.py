"""Run full baseline benchmark across test scenarios at 1 spp and 4 spp."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch

from src.baselines import (
    ASVGFDenoiser,
    NPPDDenoiser,
    OIDNDenoiser,
    OptiXTemporalDenoiser,
    SVGFDenoiser,
    TemporalOIDNDenoiser,
)
from src.baselines.dlss_rr import DLSSRayReconstruction
from src.baselines.nrd_relax import NRDRelaxDenoiser
from src.data.dataset import albedo_guide_version, compatible_prediction_cache, load_sequence_npz
from src.metrics.evaluator import SequenceEvaluator, auto_exposure_for_reference

CACHE_4SPP_SCENARIOS = {
    "02_fast_camera_disocclusion",
    "03_moving_light_shadows",
    "04_glossy_specular_reflections",
    "08_complex_real_scene",
    "09_subsurface_scattering",
    "10_hair_strands_anisotropic",
    "11_translucent_frosted_layered",
    "12_volumetric_fog_godrays",
    "13_moving_hair_strands",
    "14_realistic_face_sss",
}
CACHE_1SPP_SCENARIOS = {
    "13_moving_hair_strands",
    "14_realistic_face_sss",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--spps", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--methods", nargs="*", default=None, help="Subset of methods to run. DLSS-RR-Archive and NRD-RELAX-Archive are opt-in.")
    parser.add_argument("--append", action="store_true", help="Merge with existing CSV/JSON rows")
    parser.add_argument("--no-cache", action="store_true", help="Skip saving per-method prediction caches")
    args = parser.parse_args()

    seq_files = sorted(args.data_dir.glob("*.npz"))
    if args.only:
        only_set = set(args.only)
        seq_files = [p for p in seq_files if p.stem in only_set]
    if not seq_files:
        raise FileNotFoundError(f"No matching .npz files in {args.data_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fvvdp_dev = "cuda" if torch.cuda.is_available() else "cpu"
    ev = SequenceEvaluator(fvvdp_device=fvvdp_dev, fps=24.0)

    selected_methods = set(args.methods) if args.methods else None
    def want(name: str) -> bool:
        if selected_methods is None:
            return name not in {DLSSRayReconstruction.name, NRDRelaxDenoiser.name}
        return name in selected_methods

    need_oidn_high = want("OIDN-2.5-High") or want("T-OIDN")
    oidn_high = OIDNDenoiser(quality="high") if need_oidn_high else None
    oidn_fast = OIDNDenoiser(quality="fast") if want("OIDN-2.5-Fast") else None
    svgf = SVGFDenoiser()
    asvgf = ASVGFDenoiser()
    t_oidn = TemporalOIDNDenoiser(quality="high") if want("T-OIDN") else None
    nppd_1 = NPPDDenoiser(variant="small_2_spp") if want("NPPD-Small") else None
    nppd_4 = NPPDDenoiser(variant="small_4_spp") if want("NPPD-Small") else None
    nppd_large = NPPDDenoiser(variant="large_8_spp") if want("NPPD-Large") else None
    dlss_rr = DLSSRayReconstruction() if want(DLSSRayReconstruction.name) else None
    relax = NRDRelaxDenoiser() if want(NRDRelaxDenoiser.name) else None
    optix_t = None
    if want("OptiX-Temporal") and OptiXTemporalDenoiser is not None:
        try:
            optix_t = OptiXTemporalDenoiser()
        except Exception as exc:
            print(f"[Warn] OptiX-Temporal unavailable: {exc}")

    rows: list[dict] = []
    csv_path = args.out_dir / "baseline_benchmark.csv"
    json_path = args.out_dir / "baseline_benchmark.json"
    if args.append and csv_path.exists():
        with open(csv_path) as f:
            existing = list(csv.DictReader(f))
        target_pairs = {(p.stem, str(s)) for p in seq_files for s in args.spps}
        for r in existing:
            pair = (r["scenario"], str(r["spp"]))
            if pair not in target_pairs:
                rows.append(r)
            elif not want(r["method"]):
                rows.append(r)

    for spp in args.spps:
        nppd_small = nppd_4 if spp >= 4 else nppd_1
        for seq_path in seq_files:
            sc_name = seq_path.stem
            seq = load_sequence_npz(seq_path, spp=spp)
            ref = seq["reference"]
            mv = seq["motion_vectors"]
            disocc = seq["disocclusion"]
            exp = auto_exposure_for_reference(ref)
            print(f"\n=== Benchmarking {sc_name} @ {spp} spp (exp={exp:.3f}) ===")

            outputs: dict[str, tuple[np.ndarray, float]] = {}
            if want("Noisy"):
                outputs["Noisy"] = (seq["color"], 0.0)

            out_oh = None
            if oidn_high is not None:
                out_oh, ms_oh = oidn_high.denoise_timed(seq)
                if want(oidn_high.name):
                    outputs[oidn_high.name] = (out_oh, ms_oh)
            if oidn_fast is not None:
                outputs[oidn_fast.name] = oidn_fast.denoise_timed(seq)
            if want(svgf.name):
                outputs[svgf.name] = svgf.denoise_timed(seq)
            if want(asvgf.name):
                outputs[asvgf.name] = asvgf.denoise_timed(seq)

            if t_oidn is not None:
                t0 = time.perf_counter()
                out_toidn = t_oidn.denoise_sequence(seq, precomputed_spatial=out_oh)
                ms_fusion = (time.perf_counter() - t0) * 1000.0 / seq["color"].shape[0]
                outputs[t_oidn.name] = (out_toidn, ms_oh + ms_fusion)

            if nppd_small is not None:
                t0 = time.perf_counter()
                out_nppd_s = nppd_small.denoise_sequence(seq, spp=spp)
                ms_nppd_s = (time.perf_counter() - t0) * 1000.0 / seq["color"].shape[0]
                outputs["NPPD-Small"] = (out_nppd_s, ms_nppd_s)

            if nppd_large is not None:
                t0 = time.perf_counter()
                out_nppd_l = nppd_large.denoise_sequence(seq, spp=spp)
                ms_nppd_l = (time.perf_counter() - t0) * 1000.0 / seq["color"].shape[0]
                outputs["NPPD-Large"] = (out_nppd_l, ms_nppd_l)

            if optix_t is not None and want(optix_t.name):
                outputs[optix_t.name] = optix_t.denoise_timed(seq)

            if dlss_rr is not None:
                outputs[dlss_rr.name] = dlss_rr.denoise_timed(seq)

            if relax is not None:
                outputs[relax.name] = relax.denoise_timed(seq)

            stride = 4 if ref.shape[0] >= 64 else 2
            for method_name, (pred, ms_f) in outputs.items():
                metrics = ev.evaluate(pred, ref, mv, disocc, exposure=exp, flip_stride=stride)
                row = {
                    "scenario": sc_name,
                    "spp": int(spp),
                    "method": method_name,
                    "ms_per_frame": round(ms_f, 2),
                    "exposure": round(exp, 4),
                    **{k: round(float(v), 6) for k, v in metrics.items()},
                }
                rows.append(row)
                print(
                    f"  {method_name:14s} | {ms_f:6.1f}ms | HDR-FLIP={metrics['HDR-FLIP']:.4f} | "
                    f"FovVideoVDP={metrics['FovVideoVDP']:.3f} | tWarp={metrics['tWarp_gt']:.4f} | "
                    f"tFlicker={metrics['tFlicker']:.4f} | PSNR={metrics['PSNR']:.2f}"
                )

            if not args.no_cache:
                cache_file = cache_dir / f"{sc_name}_{spp}spp.npz"
                with np.load(seq_path, allow_pickle=False) as archive:
                    version = albedo_guide_version(archive)
                cache_payload = {}
                if args.append and compatible_prediction_cache(cache_file, version):
                    with np.load(cache_file) as prev_c:
                        cache_payload = {k: prev_c[k] for k in prev_c.files}
                cache_payload.update({
                    "albedo_guide_version": np.int32(version),
                    "reference": ref.astype(np.float16),
                    "exposure": np.array([exp], dtype=np.float32),
                    "motion_vectors": mv.astype(np.float16),
                    "disocclusion": disocc,
                })
                for mname, (pred, _) in outputs.items():
                    key = mname.replace("-", "_").replace(".", "_")
                    cache_payload[f"pred_{key}"] = np.clip(pred, 0.0, 65504.0).astype(np.float16)
                np.savez_compressed(cache_file, **cache_payload)

    rows.sort(key=lambda r: (int(r["spp"]), r["scenario"], r["method"]))
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"\nSaved benchmark results -> {csv_path} & {json_path}")


if __name__ == "__main__":
    main()
