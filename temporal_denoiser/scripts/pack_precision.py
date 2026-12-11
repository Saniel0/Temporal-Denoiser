"""Convert the release weights to a portable FP16 pack."""

import argparse
import hashlib
from pathlib import Path

import torch

from temporal_denoiser.model.precision import pack_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path("results/weights/temporal_finetuned.ckpt")
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New experiment directory"
    )
    args = parser.parse_args()
    source = torch.load(args.weights, weights_only=True, map_location="cpu")
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = pack_checkpoint(source, "fp16", digest)
    path = args.output / "fp16.pt"
    with path.open("xb") as file:
        torch.save(checkpoint, file)
    print(f"fp16 {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
