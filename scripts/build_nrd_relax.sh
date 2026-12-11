#!/usr/bin/env bash
# Build the optional headless Vulkan baseline. Requires C++17, CMake >= 3.30 and Ninja.
set -euo pipefail
cd "$(dirname "$0")/.."
sdk="$PWD/third_party/NRD"
revision=8f12a22fc90e6a3c7f5da4c9c3103633c842963a
if [[ ! -d "$sdk" ]]; then
    git clone --depth 1 --branch v4.18.0 https://github.com/NVIDIA-RTX/NRD "$sdk"
fi
if [[ "$(git -C "$sdk" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected NVIDIA NRD v4.18.0 at $sdk" >&2
    exit 1
fi
cmake -S "$sdk" -B "$sdk/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DNRD_NRI=ON -DNRD_NORMAL_ENCODING=2 -DNRD_ROUGHNESS_ENCODING=1 \
    -DNRD_SUPPORTS_QUAD_INTRINSICS=OFF -DNRI_ENABLE_XLIB_SUPPORT=OFF -DNRI_ENABLE_WAYLAND_SUPPORT=OFF
cmake --build "$sdk/build" -j 12
"${CXX:-c++}" -std=c++17 -O2 -I"$sdk/Include" -I"$sdk/Integration" \
    -I"$sdk/build/_deps/nri-src/Include" src/baselines/nrd_relax_native.cpp \
    -L"$sdk/_Bin" -lNRD -lNRI '-Wl,--disable-new-dtags,-rpath,$ORIGIN:$ORIGIN/../loader/usr/lib' -o "$sdk/_Bin/relax"
