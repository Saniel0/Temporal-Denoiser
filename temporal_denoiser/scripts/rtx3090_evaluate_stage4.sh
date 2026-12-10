#!/usr/bin/env bash
# Evaluate the best checkpoint from the completed run and preserve the original baseline table.
set -euo pipefail
cd "$(dirname "$0")/../.."
run=${1:?pass the completed run directory}
export PYTHONPATH=.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
export OPENBLAS_NUM_THREADS=1
.venv/bin/python - "$run" <<'PY'
import json
from pathlib import Path
import sys
import torch

run = Path(sys.argv[1])
expected = json.loads((run / "config.json").read_text())["steps"]
last = torch.load(run / "last.ckpt", map_location="cpu", weights_only=True)
if last["step"] != expected:
    raise SystemExit(f"Run stopped at {last['step']} of {expected}. Resume training before evaluating.")
PY
.venv/bin/python temporal_denoiser/scripts/verify_stage4.py --device cuda --weights "$run/best.ckpt"
.venv/bin/python temporal_denoiser/scripts/benchmark_stage4.py --weights "$run/best.ckpt" --output "$run/benchmark.csv" --resume
.venv/bin/python temporal_denoiser/scripts/summarize_stage4.py --candidate "$run/benchmark.csv" --output "$run/comparison.csv"
