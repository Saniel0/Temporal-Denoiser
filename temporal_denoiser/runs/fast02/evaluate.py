"""Score fast02 against the frozen FP16 release on the six held-out test scenes."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.scripts.benchmark_precision import compare_sequences

RUNS = Path("temporal_denoiser/runs")
SCENES = (
    "03_moving_light_shadows",
    "04_glossy_specular_reflections",
    "10_volumetric_fog_godrays",
    "11_moving_hair_strands",
    "13_kinetic_mirror_gallery",
    "14_chromatic_lightwell",
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New CSV path")
    args = parser.parse_args()
    models = {
        label: Stage4Denoiser(RUNS / run / "fp16.pt", "cuda").model
        for label, run in (
            ("teacher_fp16", "precision01"),
            ("fast02", "fast02"),
        )
    }
    with args.output.open("x", newline="") as stream:
        writer = None
        for row in compare_sequences(SCENES, models, control_name="teacher_fp16"):
            if not np.isfinite(
                [v for v in row.values() if not isinstance(v, str)]
            ).all():
                raise FloatingPointError(str(row))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row["scene"], row["spp"], row["variant"], row["hdr_flip"], flush=True)


if __name__ == "__main__":
    main()
