#!/usr/bin/env bash
set -euo pipefail

# Four-shard RTX 3090 render launcher for the 120-frame test suite.
# Each worker has its own Dr.Jit and OptiX caches.

mkdir -p data/test /tmp/drjit_test_s0 /tmp/drjit_test_s1 /tmp/drjit_test_s2 /tmp/drjit_test_s3 \
    /tmp/optix_test_s0 /tmp/optix_test_s1 /tmp/optix_test_s2 /tmp/optix_test_s3

EXTRA_ARGS=("$@")

PYTHONPATH=. DRJIT_CACHE_DIR=/tmp/drjit_test_s0 OPTIX_CACHE_PATH=/tmp/optix_test_s0 \
.venv/bin/python -u scripts/generate_test_suite.py --frames 120 "${EXTRA_ARGS[@]}" \
    --only 08_subsurface_scattering 07_complex_real_scene 01_indirect_gi_interior 14_chromatic_lightwell 15_lantern_alley &
PID0=$!

PYTHONPATH=. DRJIT_CACHE_DIR=/tmp/drjit_test_s1 OPTIX_CACHE_PATH=/tmp/optix_test_s1 \
.venv/bin/python -u scripts/generate_test_suite.py --frames 120 "${EXTRA_ARGS[@]}" \
    --only 11_moving_hair_strands 06_glass_caustics_fireflies 02_fast_camera_disocclusion 05_high_freq_textures_thin_geo &
PID1=$!

PYTHONPATH=. DRJIT_CACHE_DIR=/tmp/drjit_test_s2 OPTIX_CACHE_PATH=/tmp/optix_test_s2 \
.venv/bin/python -u scripts/generate_test_suite.py --frames 120 "${EXTRA_ARGS[@]}" \
    --only 10_volumetric_fog_godrays 09_translucent_frosted_layered 04_glossy_specular_reflections 03_moving_light_shadows &
PID2=$!

PYTHONPATH=. DRJIT_CACHE_DIR=/tmp/drjit_test_s3 OPTIX_CACHE_PATH=/tmp/optix_test_s3 \
.venv/bin/python -u scripts/generate_test_suite.py --frames 120 "${EXTRA_ARGS[@]}" \
    --only 12_realistic_face_sss 13_kinetic_mirror_gallery 16_midnight_medusae &
PID3=$!

result=0
for pid in "$PID0" "$PID1" "$PID2" "$PID3"; do
    wait "$pid" || result=1
done
if (( result )); then exit 1; fi
echo "All 4 test shards finished."
