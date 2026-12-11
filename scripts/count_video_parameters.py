"""Reproduce the model sizes in the benchmark videos on the render host."""
import argparse
import hashlib
import json
import math
import struct
import tempfile
from pathlib import Path

from src.baselines.nppd_wrapper import NPPDDenoiser
from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.scripts.import_stage4_prior import read_tza


def temporal_driver_candidates(path):
    """Read shape/offset metadata for the two temporal CNNs in driver 620.85.02."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "fe7293e08ee56888203012c0a632ad348d9948622524dd6ee137ad2d846c53b8":
        raise ValueError("This estimate has only been verified for the documented driver bundle")
    for start, length in struct.iter_unpack("<QQ", data[16:112]):
        version, model_tag, guide_count = struct.unpack_from("<3I", data, start)
        if version != 5 or model_tag not in (0x6A663, 0x6A6E3):
            continue
        records = set()
        selected = ()
        for index in range(guide_count):
            name, table = struct.unpack_from("<32sI", data, start + 12 + index*36)
            layers, = struct.unpack_from("<I", data, start + table)
            offsets = struct.unpack_from(f"<{layers}I", data, start + table + 4)
            records.update(offsets)
            if name.rstrip(b"\0") == b"rgb-albedo-normal3-flow":
                selected = offsets
        if not selected:
            raise ValueError("Missing temporal RGB/albedo/normal/flow configuration")
        counts = {}
        boundaries = sorted(records) + [length]
        for offset, end in zip(boundaries, boundaries[1:]):
            dims = struct.unpack_from("<4I", data, start + offset)
            counts[offset] = math.prod(dims) + dims[0]
            if end - offset != 16 + 2 * counts[offset]:
                raise ValueError("Packed tensor size does not match the inferred weights and biases")
        yield hex(model_tag), len(selected), sum(counts[offset] for offset in selected)


def rr_setup_uploads(size):
    """Measure transfers made by NGX before the first frame supplies any image data."""
    import numpy as np
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function
    from src.baselines import _dlss_rr
    from src.baselines.dlss_rr import _projection

    torch.cuda.init()
    image = np.ones((size, size, 4), dtype=np.float32)
    guides = dict(color=image, diffuse=image, specular=image, normal=image,
                  roughness=image[..., 0], depth=image[..., 0], motion=image[..., :2],
                  view=np.eye(4, dtype=np.float32), projection=_projection(60, size, size))

    def first_frame(_):
        torch.cuda.synchronize()
        with record_function("rr_first_frame"):
            return guides

    with tempfile.TemporaryDirectory(prefix="rr-count-") as work:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            _dlss_rr.reconstruct(1, size, size, first_frame, work)
        path = Path(work) / "trace.json"
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    start = next(e["ts"] for e in events if e.get("name") == "rr_first_frame")
    return sorted(e["args"]["bytes"] for e in events
                  if e.get("cat") == "gpu_memcpy" and e["ts"] < start
                  and e["name"].startswith("Memcpy HtoD"))


def estimate_rr_parameters():
    small = rr_setup_uploads(256)
    large = rr_setup_uploads(512)
    if not small or small != large:
        raise RuntimeError("Could not isolate a resolution-independent NGX setup payload")
    total = sum(small)
    print(f"DLSS RR: {len(small)} setup uploads, {total:,} bytes at both resolutions, "
          f"{total / 2e6:.2f}M FP16-equivalent scalars (includes padding and constants)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optix-bundle", type=Path, help="Optional installed NVIDIA nvoptix.bin")
    parser.add_argument("--dlss-rr", action="store_true", help="Profile setup uploads of the active CUDA RR model")
    args = parser.parse_args()
    if args.dlss_rr:
        estimate_rr_parameters()
    oidn = read_tza(Path("third_party/oidn-weights/rt_hdr_calb_cnrm_large.tza"))
    print("OIDN-High", sum(weight.numel() for weight in oidn.values()))
    for weights in ("temporal_denoiser/runs/precision01/fp16.pt", "temporal_denoiser/runs/fast02/fp16.pt"):
        denoiser = Stage4Denoiser(weights, "cpu")
        print(denoiser.name, sum(p.numel() for p in denoiser.model.parameters()))
    for name in ("small_2_spp", "small_4_spp", "large_8_spp"):
        model = NPPDDenoiser(name, device="cpu")
        count = sum(p.numel() for m in (model.encoder, model.weight_predictor) for p in m.parameters())
        print(name, count)
    if args.optix_bundle:
        for tag, layers, count in temporal_driver_candidates(args.optix_bundle):
            print("OptiX temporal candidate", tag, layers, "layers,", count, "inferred parameters")


if __name__ == "__main__":
    main()
