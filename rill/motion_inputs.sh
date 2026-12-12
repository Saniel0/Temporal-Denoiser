#!/usr/bin/env bash
# Motion input experiments matched to the Ochre training schedule.
source "$(dirname "${BASH_SOURCE[0]}")/schedule.sh"
name=${1:?Specify pace, orbit or shear}
flags=()
case "$name" in
    pace) flags+=(--velocity speed) ;;
    orbit) flags+=(--velocity phase) ;;
    shear) flags+=(--velocity relative) ;;
    *) echo "Unknown motion model $name" >&2; exit 1 ;;
esac
train_crest "$name" "${flags[@]}"
