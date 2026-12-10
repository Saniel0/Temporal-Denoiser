#!/usr/bin/env bash
set -euo pipefail

# Scaled training dataset generation on RTX 3090 (CUDA) for ~117 GB free disk budget & 128 GB RAM.
# Generates 286 diverse 32-frame sequences (26 per archetype across all 11 zero-overlap archetypes) @ 384x384 (~88-91 GB, RAM-resident in 128 GB):
#   PBR+bitmaps, baffled indirect GI, volumetric SSS, frosted/layered translucency,
#   procedural hair/strands (static + non-rigid swaying), volumetric fog/god-rays,
#   caustics/fireflies, glossy parallax, realistic facial SSS portraits,
#   unused Mitsuba production scenes (car2/coffee/spaceship/volumetric-caustic),
#   and open-world Poly Haven CC0 HDRI + architectural clutter scenes.
# Safe to interrupt and re-run (existing .npz files are automatically skipped).

# Launch N concurrent GPU workers (default 4; override via NUM_SHARDS=6 bash ...) with isolated Dr.Jit/OptiX caches + 4-thread async zlib compression
NUM_SHARDS="${NUM_SHARDS:-4}"
mkdir -p data/train_rtx3090

PIDS=()
for ((SHARD=0; SHARD<NUM_SHARDS; SHARD++)); do
    mkdir -p "/tmp/drjit_shard${SHARD}" "/tmp/optix_shard${SHARD}"
    PYTHONPATH=. DRJIT_CACHE_DIR="/tmp/drjit_shard${SHARD}" OPTIX_CACHE_PATH="/tmp/optix_shard${SHARD}" \
    .venv/bin/python -u scripts/generate_train_set.py \
        --out-dir data/train_rtx3090 \
        --prefix train_v2 \
        --num-seqs 286 \
        --start-idx 0 \
        --shard-id "${SHARD}" \
        --num-shards "${NUM_SHARDS}" \
        --width 384 \
        --height 384 \
        --frames 32 \
        --ref-spp 1024 \
        --save-8spp-samples \
        --include-4spp-qmc &
    PIDS+=($!)
done

wait "${PIDS[@]}"

echo "Done! Verify dataset loading with:"
echo "  .venv/bin/python -c \"from src.data.dataset import SequenceDenoisingDataset; ds = SequenceDenoisingDataset('data/train_rtx3090'); print('Total sequences:', len(ds))\""
