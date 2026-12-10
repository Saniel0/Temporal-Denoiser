"""Read the pinned Apache-2.0 Intel weight file and initialize a hybrid checkpoint."""

import argparse
import hashlib
import struct
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.model.temporal_filter import TemporalFilter

SHA256 = "08130cdc4f33b7a513d0073757f089ac830f900613bb5bad72ca42c52b934465"


def read_tza(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Expected the pinned rt_hdr_calb_cnrm_large.tza")
    magic, major, minor, off = struct.unpack_from("<HBBQ", data)
    if (magic, major, minor) != (0x41D7, 2, 0):
        raise ValueError("Unsupported TZA version")
    (count,) = struct.unpack_from("<I", data, off)
    off += 4
    tensors = {}
    for _ in range(count):
        (length,) = struct.unpack_from("<H", data, off)
        off += 2
        name = data[off : off + length].decode()
        off += length
        dims = data[off]
        off += 1
        shape = struct.unpack_from("<" + "I" * dims, data, off)
        off += 4 * dims
        layout = data[off : off + dims + 1]
        off += dims + 1
        (pos,) = struct.unpack_from("<Q", data, off)
        off += 8
        if layout not in (b"oihwh", b"xh"):
            raise ValueError(f"Unsupported layout for {name}")
        a = np.frombuffer(
            data, dtype="<f2", count=int(np.prod(shape)), offset=pos
        ).reshape(shape)
        tensors[name] = torch.from_numpy(a.astype("f4"))
    return tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tza", type=Path, required=True)
    parser.add_argument("--temporal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(403)
    model = TemporalFilter(with_prior=True)
    base = torch.load(args.temporal, map_location="cpu", weights_only=True)["model"]
    original = TemporalFilter()
    original.load_state_dict(base)
    params = model.state_dict()
    params.update(base)
    tza = read_tza(args.tza)
    names = [
        (f"enc_conv{i + 1}{letter}", f"prior.encoder.{i}.{index}")
        for i in range(5)
        for letter, index in (("a", 0), ("b", 2))
    ]
    names += [
        (f"dec_conv{4 - i}{letter}", f"prior.decoder.{i}.{index}")
        for i in range(4)
        for letter, index in (("a", 0), ("b", 2))
    ]
    for source, dest in names + [("dec_conv1c", "prior.rgb")]:
        for suffix in ("weight", "bias"):
            params[dest + "." + suffix] = tza.pop(source + "." + suffix)
    if tza:
        raise ValueError(f"Unexpected upstream tensors {list(tza)}")
    model.load_state_dict(params)
    torch.save(dict(model=model.state_dict(), with_prior=True), args.output)


if __name__ == "__main__":
    main()
