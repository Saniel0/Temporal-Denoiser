#!/usr/bin/env bash
set -euo pipefail

# Scaled training dataset generation on RTX 3090 (CUDA) for ~150 GB free disk budget.
# Generates 300 diverse 32-frame sequences @ 384x384 (384 spp reference) across all 9 archetypes:
#   PBR+bitmaps, baffled indirect GI, volumetric SSS, frosted/layered translucency,
#   procedural hair/strands (static + non-rigid swaying), volumetric fog/god-rays,
#   caustics/fireflies, glossy parallax, and realistic facial SSS portraits (LPS Head).
# Safe to interrupt and re-run (existing .npz files are automatically skipped).

mkdir -p data/train_rtx3090

# Launch 2 concurrent GPU workers + 4-thread async zlib compression per worker
.venv/bin/python -u scripts/generate_train_set.py \
    --out-dir data/train_rtx3090 \
    --prefix train_v2 \
    --num-seqs 300 \
    --start-idx 0 \
    --shard-id 0 \
    --num-shards 2 \
    --width 384 \
    --height 384 \
    --frames 32 \
    --ref-spp 384 \
    --include-8spp &
PID0=$!

.venv/bin/python -u scripts/generate_train_set.py \
    --out-dir data/train_rtx3090 \
    --prefix train_v2 \
    --num-seqs 300 \
    --start-idx 0 \
    --shard-id 1 \
    --num-shards 2 \
    --width 384 \
    --height 384 \
    --frames 32 \
    --ref-spp 384 \
    --include-8spp &
PID1=$!

wait $PID0 $PID1

echo "Done! Verify dataset loading with:"
echo "  .venv/bin/python -c \"from src.data.dataset import SequenceDenoisingDataset; ds = SequenceDenoisingDataset('data/train_rtx3090'); print('Total sequences:', len(ds))\""
