#!/usr/bin/env bash
set -euo pipefail

# Setup script for Linux + NVIDIA RTX 3090 (CUDA) training & rendering node.
# Usage: bash scripts/setup_rtx3090.sh

echo "=== Checking GPU ==="
nvidia-smi

echo "=== Installing Python environment with uv (CUDA PyTorch + Mitsuba 3) ==="
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --python 3.13
# Ensure PyTorch CUDA wheel is installed (uv default on Linux pulls CUDA wheels, verify!)
.venv/bin/python -c "
import torch, mitsuba as mi
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')
mi.set_variant('cuda_ad_rgb', 'llvm_ad_rgb', 'scalar_rgb')
print('mitsuba:', mi.__version__, 'variant:', mi.variant())
"

echo "=== Optional: Install Intel OIDN CLI if not already installed ==="
which oidnDenoise || echo "Note: Download OIDN Linux binary from https://github.com/RenderKit/oidn/releases if you want to re-run OIDN baselines on Linux."
