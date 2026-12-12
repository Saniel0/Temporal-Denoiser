"""Disable learned decisions in the selected architecture on the original validation split."""

import argparse
import json
from pathlib import Path

import torch

from temporal_denoiser.runs.hybrid2ms01.model import load_model
from temporal_denoiser.runs.hybrid2ms01.train import SPLIT, validate

RUN = Path(__file__).parent


def main(args):
    split = json.loads(SPLIT.read_text())
    rows = {}
    for mode in ("fixed_head", "fixed_history_gate", "fixed_spatial_weights"):
        m = load_model(args.weights, half=True)
        with torch.no_grad():
            if mode == "fixed_head":
                m.head.weight.zero_()
                m.head.bias.zero_()
                m.head.bias[5] = 2.0
            elif mode == "fixed_history_gate":
                m.head.weight[:1].zero_()
                m.head.bias[:1].zero_()
            else:
                m.head.weight[1:10].zero_()
                m.head.bias[1:10].zero_()
                m.head.bias[5] = 2.0
        rows[mode] = validate(m, split, "ablate_" + mode)
        (RUN / "ablation.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    main(p.parse_args())
