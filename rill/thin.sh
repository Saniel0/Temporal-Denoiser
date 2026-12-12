#!/usr/bin/env bash
# Reduced-width experiments matched to the Ochre training schedule.
source "$(dirname "${BASH_SOURCE[0]}")/schedule.sh"
name=${1:?Specify linen or vellum}
flags=()
case "$name" in
    linen) flags+=(--native-outer --thin outer) ;;
    vellum) flags+=(--full-grid --thin flat --teacher "$parents/fresco.pt" --transfer-weight 6) ;;
    *) echo "Unknown full-resolution model $name" >&2; exit 1 ;;
esac
train_crest "$name" "${flags[@]}"
