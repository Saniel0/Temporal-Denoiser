"""Standalone spatial branch diagnostic. OIDN is benchmarked with the fine-tuned FP16 coefficients."""

import csv
import ctypes as C
import itertools
import struct
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch

from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.runs.fp16_speed01.native_probe import CLIP
from temporal_denoiser.scripts.import_stage4_prior import read_tza

ROOT = Path("results/cache/fp16_speed02")
RUN = Path("temporal_denoiser/runs/fp16_speed02")


def coefficient_blob():
    p = Path("third_party/oidn-weights/rt_hdr_calb_cnrm_large.tza")
    templates = read_tza(p)
    blob = bytearray(p.read_bytes())
    off = struct.unpack_from("<Q", blob, 4)[0] + 4
    state = torch.load(
        "temporal_denoiser/runs/precision01/fp16.pt",
        map_location="cpu",
        weights_only=True,
    )["model"]
    layers = {"dec_conv1c": "prior.rgb"}
    for i in range(5):
        for letter, index in [("a", 0), ("b", 2)]:
            layers[f"enc_conv{i + 1}{letter}"] = f"prior.encoder.{i}.{index}"
            if i < 4:
                layers[f"dec_conv{4 - i}{letter}"] = f"prior.decoder.{i}.{index}"
    for _ in range(len(templates)):
        length = struct.unpack_from("<H", blob, off)[0]
        off += 2
        name = blob[off : off + length].decode()
        off += length
        dims = blob[off]
        off += 1 + dims * 4 + dims + 1
        pos = struct.unpack_from("<Q", blob, off)[0]
        off += 8
        base, suffix = name.split(".")
        value = state[layers[base] + "." + suffix]
        assert value.shape == templates[name].shape and value.dtype == torch.float16
        data = value.contiguous().numpy().tobytes()
        blob[pos : pos + len(data)] = data
    return C.create_string_buffer(bytes(blob), len(blob))


@torch.inference_mode()
def main():
    with np.load(CLIP) as z:
        x = [
            torch.from_numpy(z[k][0].astype("f4")).cuda()
            for k in ("color", "albedo", "normal")
        ]
    h, w, _ = x[0].shape
    guide = torch.cat(x, -1).unsqueeze(0)
    scale = frame_scale(x[0].permute(2, 0, 1).unsqueeze(0))
    exposure = 0.18 / scale.item()
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    log = trt.Logger(trt.Logger.ERROR)
    rt = trt.Runtime(log)
    eng = rt.deserialize_cuda_engine((ROOT / "prior.plan").read_bytes())
    ctx = eng.create_execution_context()
    spatial = torch.empty_like(x[0])
    for n, v in [("guides_nhwc", guide), ("scale", scale), ("prior_nhwc", spatial)]:
        if not ctx.set_tensor_address(n, v.data_ptr()):
            raise RuntimeError(f"Could not bind spatial tensor {n}")
    lib = C.CDLL(str(Path.home() / ".local/oidn/lib/libOpenImageDenoise.so"))
    ptr = C.c_void_p
    cp = C.c_char_p
    i32 = C.c_int
    sz = C.c_size_t

    def fn(name, result, *args):
        f = getattr(lib, "oidn" + name)
        f.restype = result
        f.argtypes = list(args)
        return f

    dev = fn("NewCUDADevice", ptr, C.POINTER(i32), C.POINTER(ptr), i32)(
        C.byref(i32(torch.cuda.current_device())), C.byref(ptr(stream.cuda_stream)), 1
    )
    geterr = fn("GetDeviceError", i32, ptr, C.POINTER(cp))

    def check():
        msg = cp()
        err = geterr(dev, C.byref(msg))
        assert not err, (err, msg.value)

    assert dev
    fn("CommitDevice", None, ptr)(dev)
    check()
    blob = coefficient_blob()
    filters = []
    out = []
    for quality in [6, 5]:
        f = fn("NewFilter", ptr, ptr, cp)(dev, b"RT")
        o = torch.empty_like(x[0])
        out.append(o)
        for name, value in zip([b"color", b"albedo", b"normal", b"output"], [*x, o]):
            fn("SetSharedFilterImage", None, ptr, cp, ptr, i32, sz, sz, sz, sz, sz)(
                f, name, value.data_ptr(), 3, w, h, 0, 0, 0
            )
        fn("SetSharedFilterData", None, ptr, cp, ptr, sz)(
            f, b"weights", blob, C.sizeof(blob)
        )
        fn("SetFilterFloat", None, ptr, cp, C.c_float)(f, b"inputScale", exposure)
        for name in [b"hdr", b"cleanAux"]:
            fn("SetFilterBool", None, ptr, cp, C.c_bool)(f, name, True)
        for name, v in [(b"quality", quality), (b"maxMemoryMB", 8192)]:
            fn("SetFilterInt", None, ptr, cp, i32)(f, name, v)
        fn("CommitFilter", None, ptr)(f)
        check()
        filters.append(f)
    execute = fn("ExecuteFilterAsync", None, ptr)
    modes = {
        "portable_prior_trt": lambda: ctx.execute_async_v3(stream.cuda_stream),
        "oidn_large_high": lambda: execute(filters[0]),
        "oidn_large_balanced_math": lambda: execute(filters[1]),
    }
    stats = {n: [] for n in modes}
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        for j in range(8):
            for k in list(modes) if j % 2 == 0 else list(reversed(modes)):
                events = [torch.cuda.Event(enable_timing=True) for i in range(13)]
                events[0].record()
                for t in events[1:]:
                    modes[k]()
                    t.record()
                events[-1].synchronize()
                check()
                if j >= 2:
                    stats[k].extend(
                        a.elapsed_time(b) for a, b in itertools.pairwise(events)
                    )
    with (RUN / "oidn_spatial.csv").open("x") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "spatial_only",
                "frames",
                "median_ms",
                "p95_ms",
                "log_mae_to_portable_prior",
                "interior_log_mae_128px_border_excluded",
            ]
        )
        for (n, ts), v in zip(stats.items(), [spatial, *out]):
            assert v.isfinite().all() and v.abs().max() > 0
            d = (spatial.log1p() - v.log1p()).abs()
            row = [
                n,
                len(ts),
                float(np.median(ts)),
                float(np.percentile(ts, 95)),
                d.mean().item(),
                d[128:-128, 128:-128].mean().item(),
            ]
            writer.writerow(row)
            print(row, flush=True)
    for f in filters:
        fn("ReleaseFilter", None, ptr)(f)
    fn("ReleaseDevice", None, ptr)(dev)


if __name__ == "__main__":
    main()
