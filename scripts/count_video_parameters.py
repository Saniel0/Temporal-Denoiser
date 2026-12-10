"""Reproduce the model sizes in the benchmark videos on the render host."""
import argparse
import hashlib
import math
import struct
from pathlib import Path

from src.baselines.nppd_wrapper import NPPDDenoiser
from temporal_denoiser.model.temporal_filter import TemporalFilter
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optix-bundle", type=Path, help="Optional installed NVIDIA nvoptix.bin")
    args = parser.parse_args()
    oidn = read_tza(Path("third_party/oidn-weights/rt_hdr_calb_cnrm_large.tza"))
    print("OIDN-High", sum(weight.numel() for weight in oidn.values()))
    print("Fine-tuned model", sum(p.numel() for p in TemporalFilter(with_prior=True).parameters()))
    for name in ("small_2_spp", "large_8_spp"):
        model = NPPDDenoiser(name, device="cpu")
        count = sum(p.numel() for m in (model.encoder, model.weight_predictor) for p in m.parameters())
        print(name, count)
    if args.optix_bundle:
        for tag, layers, count in temporal_driver_candidates(args.optix_bundle):
            print("OptiX temporal candidate", tag, layers, "layers,", count, "inferred parameters")


if __name__ == "__main__":
    main()
