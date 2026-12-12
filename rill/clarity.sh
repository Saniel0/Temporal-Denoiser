#!/usr/bin/env bash
# Validation-selected parent, independent ray draws, identical optimization settings.
source "$(dirname "${BASH_SOURCE[0]}")/schedule.sh"
name=${1:?Specify gauze or wick}
parent=${2:?Specify the chosen backbone by name}
case "$parent" in
    linen|atrium|ochre) ;;
    *) echo "Unsupported parent $parent" >&2; exit 1 ;;
esac
flags=(--lag --rigid --teacher "$parents/fresco.pt" --transfer-weight 4 --clarity)
case "$name" in
    gauze) ;;
    wick) flags+=(--ribbons) ;;
    *) echo "Unknown clarity model $name" >&2; exit 1 ;;
esac
train_variant "$name" "$parent" 24171 .000105 "${flags[@]}"
