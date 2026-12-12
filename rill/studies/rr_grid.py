"""Benchmark only. Vary NGX input and output extents independently, tracing work grids."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from rill.studies.rr_launches import frames, profile


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Unrecognized NGX benchmark adapter at {before}")
    return source.replace(before, after)


def adapter(root):
    # Reuse the repository's optional host-side NGX adapter in a scratch build.
    # No change to the installed benchmark, driver, native modules or model.
    sdk = Path("third_party/dlss_rr_sdk").resolve()
    src = Path("src/baselines/dlss_rr_native.cpp").read_text()
    src = src[: src.index("struct Event {")]
    src = replace_once(
        src,
        "void start(unsigned w, unsigned h,",
        "void start(unsigned w, unsigned h, unsigned ow, unsigned oh, unsigned preset,",
    )
    src = replace_once(
        src, "f.InWidth = f.InTargetWidth = w;", "f.InWidth = w; f.InTargetWidth = ow;"
    )
    src = replace_once(
        src,
        "f.InHeight = f.InTargetHeight = h;",
        "f.InHeight = h; f.InTargetHeight = oh;",
    )
    src = replace_once(
        src,
        "f.InPerfQualityValue = NVSDK_NGX_PerfQuality_Value_DLAA;",
        """
        if (w == ow) {
            f.InPerfQualityValue = NVSDK_NGX_PerfQuality_Value_DLAA;
            params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA, preset);
        } else if (w*2 == ow) {
            f.InPerfQualityValue = NVSDK_NGX_PerfQuality_Value_MaxPerf;
            params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance, preset);
        } else {
            f.InPerfQualityValue = NVSDK_NGX_PerfQuality_Value_MaxQuality;
            params->Set(NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality, preset);
        }""",
    )
    src = replace_once(
        src,
        "int frames, int h, int w, py::function frame_at,",
        "int frames, int h, int w, int oh, int ow, unsigned preset, py::function frame_at,",
    )
    src = replace_once(
        src,
        "ctx.start(w, h, log_dir);",
        """
    if (w < 1 || h < 1 || ow > 3840 || oh > 2160 || ow < w || oh < h
        || w*oh != h*ow || (ow != w && ow != 2*w && 2*ow != 3*w))
        throw std::invalid_argument("unsupported test extent");
    ctx.start(w, h, ow, oh, preset, log_dir);""",
    )
    src = replace_once(
        src, "output.allocate(w, h, 4, true);", "output.allocate(ow, oh, 4, true);"
    )
    src = replace_once(
        src, "result({frames, h, w, 3});", "result({frames, oh, ow, 3});"
    )
    src = replace_once(
        src,
        "const size_t pixels = size_t(h) * w;",
        "const size_t pixels = size_t(oh) * ow;",
    )
    src += 'PYBIND11_MODULE(_dlss_rr, m) { m.def("reconstruct", &reconstruct); }'
    native = root / "src/baselines"
    native.mkdir(parents=True)
    (native / "dlss_rr_native.cpp").write_text(src)
    build = root / "scripts/build_dlss_rr.py"
    build.parent.mkdir()
    build.write_bytes(Path("scripts/build_dlss_rr.py").read_bytes())
    subprocess.run([sys.executable, str(build), "--sdk", str(sdk)], check=True)
    (lib,) = native.glob("_dlss_rr*.so")
    spec = importlib.util.spec_from_file_location("_dlss_rr", lib)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(folder, presets):
    folder.mkdir(exist_ok=True, parents=True)
    small = frames()
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        rr = adapter(Path(tmp))
        for w, outputs in (
            (960, (960, 1440, 1920)),
            (1280, (1280, 1920)),
            (1920, (1920,)),
        ):
            h = w * 9 // 16
            data = [
                {
                    k: np.tile(a, (3, 4) + (1,) * (a.ndim - 2))[:h, :w].copy()
                    if a.shape[:2] == (512, 512)
                    else a
                    for k, a in f.items()
                }
                for f in small
            ]
            for ow in outputs:
                oh = ow * 9 // 16
                for hint in presets:
                    result = profile(rr, hint, data, folder, target=(ow, oh))
                    records.append(
                        {"input": [w, h], "output": [ow, oh], "hint": hint, **result}
                    )
                    (folder / "runs.json").write_text(
                        json.dumps(records, indent=2) + "\n"
                    )
    dll = Path("/usr/lib/libnvidia-ngx-builtin-dlssd.so").resolve()
    (folder / "version.json").write_text(
        json.dumps(
            {
                "library": dll.name,
                "sha256": hashlib.sha256(dll.read_bytes()).hexdigest(),
                "torch": str(torch.__version__),
                "device": torch.cuda.get_device_name(),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--presets", type=int, nargs="+", default=[0, 5, 6])
    opt = p.parse_args()
    run(opt.folder, opt.presets)
