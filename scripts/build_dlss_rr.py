"""Build the optional Linux x86-64 NGX CUDA baseline against a local DLSS SDK."""
import argparse
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, default=ROOT / "third_party/dlss_rr_sdk")
    parser.add_argument("--cuda-include", type=Path, help="directory containing NVIDIA cuda.h")
    args = parser.parse_args()
    packages = Path(sysconfig.get_path("platlib"))
    cuda_includes = [args.cuda_include] if args.cuda_include else [
        *sorted((packages / "nvidia").glob("*/include")), Path("/usr/local/cuda/include")
    ]
    cuda_inc = next((p for p in cuda_includes if (p / "cuda.h").is_file()), None)
    if cuda_inc is None:
        parser.error("supply --cuda-include pointing to the CUDA Driver API headers")
    native = ROOT / "src/baselines"
    target = native / ("_dlss_rr" + sysconfig.get_config_var("EXT_SUFFIX"))
    with tempfile.TemporaryDirectory(dir=native) as build:
        binary = Path(build) / target.name
        subprocess.run([
            os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-shared", "-fPIC",
            "-fvisibility=hidden", "-I" + sysconfig.get_path("include"),
            "-I" + str(packages / "torch/include"), "-I" + str(cuda_inc),
            "-I" + str(args.sdk / "include"), str(native / "dlss_rr_native.cpp"),
            str(args.sdk / "lib/Linux_x86_64/libnvsdk_ngx.a"), "-lcuda", "-ldl", "-o", str(binary),
        ], check=True)
        binary.replace(target)
    print(target)


if __name__ == "__main__":
    main()
