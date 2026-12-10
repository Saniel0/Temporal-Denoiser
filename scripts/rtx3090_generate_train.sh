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

# Launch N concurrent GPU workers (default 4; override via NUM_SHARDS=6 bash ...) with isolated Dr.Jit/OptiX caches + process recycling every SEQS_PER_RECYCLE renders
NUM_SHARDS="${NUM_SHARDS:-4}"
SEQS_PER_RECYCLE="${SEQS_PER_RECYCLE:-6}"
LOG_PREFIX="${LOG_PREFIX:-}"
mkdir -p data/train_rtx3090

run_shard() {
    local shard="$1"
    local failures=0
    local rc=0
    mkdir -p "/tmp/drjit_shard${shard}" "/tmp/optix_shard${shard}"

    while true; do
        set +e
        PYTHONPATH=. DRJIT_CACHE_DIR="/tmp/drjit_shard${shard}" OPTIX_CACHE_PATH="/tmp/optix_shard${shard}" \
        .venv/bin/python -u scripts/generate_train_set.py \
            --out-dir data/train_rtx3090 \
            --prefix train_v2 \
            --num-seqs 286 \
            --start-idx 0 \
            --shard-id "${shard}" \
            --num-shards "${NUM_SHARDS}" \
            --width 384 \
            --height 384 \
            --frames 32 \
            --ref-spp 1024 \
            --save-8spp-samples \
            --include-4spp-qmc \
            --max-seqs-per-run "${SEQS_PER_RECYCLE}"
        rc=$?
        set -e

        if [ "${rc}" -eq 0 ]; then
            echo "[supervisor shard ${shard}] Completed cleanly."
            return 0
        elif [ "${rc}" -eq 42 ]; then
            failures=0
            sleep 1
        else
            failures=$((failures + 1))
            echo "[supervisor shard ${shard}] Exit ${rc} (failure ${failures}/5); clearing caches and retrying..."
            rm -rf "/tmp/drjit_shard${shard:?}"/* "/tmp/optix_shard${shard:?}"/*
            if [ "${failures}" -ge 5 ]; then
                echo "[supervisor shard ${shard}] Aborting after ${failures} consecutive failures."
                return "${rc}"
            fi
            sleep 3
        fi
    done
}

PIDS=()
for ((SHARD=0; SHARD<NUM_SHARDS; SHARD++)); do
    if [ -n "${LOG_PREFIX}" ]; then
        run_shard "${SHARD}" > "${LOG_PREFIX}${SHARD}.log" 2>&1 &
    else
        run_shard "${SHARD}" &
    fi
    PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
    wait "${pid}" || FAIL=1
done
if [ "${FAIL}" -ne 0 ]; then
    echo "One or more shards failed!"
    exit 1
fi

echo "Done! Verify dataset loading with:"
echo "  .venv/bin/python -c \"from src.data.dataset import SequenceDenoisingDataset; ds = SequenceDenoisingDataset('data/train_rtx3090'); print('Total sequences:', len(ds))\""
