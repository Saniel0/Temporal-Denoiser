#!/usr/bin/env bash
# Native-grid experiments matched to the Ochre training schedule.
source "$(dirname "${BASH_SOURCE[0]}")/schedule.sh"
name=${1:-fresco}
flags=()
case "$name" in
    fresco) flags+=(--full-grid) ;;
    atrium) flags+=(--native-outer) ;;
    glint) flags+=(--teacher "$parents/fresco.pt" --transfer-weight 6) ;;
    lattice) flags+=(--correspondence moments) ;;
    *) echo "Unknown full-resolution model $name" >&2; exit 1 ;;
esac
train_crest "$name" "${flags[@]}"
