#!/usr/bin/env bash
set -euo pipefail

# Four-shard RTX 3090 render launcher for the 16 x 120-frame test suite.
# Isolates DRJIT_CACHE_DIR / OPTIX_CACHE_PATH per shard and balances volpath/hair costs
# so all 4 shards finish close together while keeping GPU SMs saturated.

mkdir -p data/test /tmp/drjit_test_s0 /tmp/drjit_test_s1 /tmp/drjit_test_s2 /tmp/drjit_test_s3 \
    /tmp/optix_test_s0 /tmp/optix_test_s1 /tmp/optix_test_s2 /tmp/optix_test_s3

EXTRA_ARGS=("$@")

PYTHONPATH=. DRJIT_CACHE_DIR=/tmp/drjit_test_s0 OPTIX_CACHE_PATH=/tmp/optix_test_s0 \
.venv/bin/python -u scripts/generate_test_suite.py --frames 120 "${EXTRA_ARGS[@]}" \
    --only 09_subsurface_scattering 08_complex_real_scene 01_indirect_gi_interior 16_chromatic_lightwell &
PID0=$!

PYTHONPATH=. DRJIT_CACHE_DIR=/tmp/drjit_test_s1 OPTIX_CACHE_PATH=/tmp/optix_test_s1 \
.venv/bin/python -u scripts/generate_test_suite.py --frames 120 "${EXTRA_ARGS[@]}" \
    --only 13_moving_hair_strands 07_glass_caustics_fireflies 02_fast_camera_disocclusion 06_high_freq_textures_thin_geo &
PID1=$!

PYTHONPATH=. DRJIT_CACHE_DIR=/tmp/drjit_test_s2 OPTIX_CACHE_PATH=/tmp/optix_test_s2 \
.venv/bin/python -u scripts/generate_test_suite.py --frames 120 "${EXTRA_ARGS[@]}" \
    --only 12_volumetric_fog_godrays 11_translucent_frosted_layered 04_glossy_specular_reflections 05_moving_objects_contact 03_moving_light_shadows &
PID2=$!

PYTHONPATH=. DRJIT_CACHE_DIR=/tmp/drjit_test_s3 OPTIX_CACHE_PATH=/tmp/optix_test_s3 \
.venv/bin/python -u scripts/generate_test_suite.py --frames 120 "${EXTRA_ARGS[@]}" \
    --only 14_realistic_face_sss 10_hair_strands_anisotropic 15_kinetic_mirror_gallery &
PID3=$!

result=0
for pid in "$PID0" "$PID1" "$PID2" "$PID3"; do
    wait "$pid" || result=1
done
if (( result )); then exit 1; fi
echo "All 4 test shards finished."
