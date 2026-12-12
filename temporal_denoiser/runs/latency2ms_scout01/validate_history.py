"""Measure reference-relative quality of learned reconstruction and its history."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
import flip_evaluator

from latency_probe import Probe, up
from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_paired_temporal import load_pair
from temporal_denoiser.scripts.train_full_temporal import predict
from src.metrics.evaluator import auto_exposure_for_reference

RUN = Path(__file__).parent


@torch.inference_mode()
def main():
    models = {}
    for key, kind in (("learned", 0), ("hybrid-tile", 2)):
        m = Probe(kind).cuda().eval()
        m.load_state_dict(torch.load(RUN / (key + ".pt"), map_location="cpu", weights_only=True))
        models[key] = m
    fast = Stage4Denoiser("temporal_denoiser/runs/fast02/fp16.pt", "cuda").model.eval()
    rows = []
    split = json.loads(SPLIT.read_text())["validation"]
    for spp in (1, 4):
        for seq in split:
            frames, ref = load_pair(ROOT / "validation" / f"{seq}_1.npz", spp)
            frames = frames[:1]
            clean = ref.permute(0, 2, 3, 1).contiguous().cpu().numpy()
            exposure = auto_exposure_for_reference(clean)
            predictions = {"fast02": predict(fast, frames, False)[0]}
            for name, model in models.items():
                state = model.empty_state(frames[:, 0])
                blank = torch.zeros_like(state)
                sequence, reset, analytic = [], [], []
                for frame in frames.unbind(1):
                    inputs = frame.split((3, 3, 3, 1, 1, 2), 1)
                    result, state = model(*inputs, state)
                    sequence.append(result)
                    reset.append(model(*inputs, blank)[0])
                    if model.coarse:
                        analytic.append(up(state[:, :3]))
                predictions[name] = torch.cat(sequence)
                predictions[name + "-reset"] = torch.cat(reset)
                if analytic:
                    predictions["slow-rgb-only"] = torch.cat(analytic)
            for name, predictions_t in predictions.items():
                hdr = predictions_t.permute(0, 2, 3, 1).contiguous().cpu().numpy()
                scores = []
                for t in (0, 4, 8, 12):
                    _, score, _ = flip_evaluator.evaluate(clean[t] * exposure, hdr[t] * exposure, "HDR", inputsRGB=False, applyMagma=False, computeMeanError=True)
                    scores.append(score)
                rows.append(dict(spp=spp, name=name, sequence=seq, hdr_flip=float(np.mean(scores))))
        for name in predictions:
            print(spp, name, round(np.mean([r["hdr_flip"] for r in rows if r["spp"] == spp and r["name"] == name]), 5), flush=True)
    with (RUN / "history_flip.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
