#!/usr/bin/env bash
# Common schedule for the matched Crest and Linen descendants.
set -euo pipefail

train_variant() {
    local name=$1 parent=$2 seed=$3 lr=$4
    shift 4
    : "${RUN:?Set RUN to an output directory}"
    : "${BANK:?Set BANK to the corrected long training windows}"
    test -s "$BANK/ready.json" && test -s "$BANK/guides.json" || {
        echo "Missing prepared motion-v2 windows in $BANK" >&2
        return 1
    }
    test ! -e "$RUN/$name" || { echo "Existing run $RUN/$name" >&2; return 1; }
    python -u -m rill.train --out "$RUN/$name" --resume "$parents/$parent.pt" \
        --steps 1600 --seed "$seed" --bank "$BANK" --rotate 800 --interval 400 \
        --lr "$lr" --length 24 --batch 4 --palette --color-loss --relight \
        --lines --materials --host-bank --flutes --boundaries --glide --layered \
        --silk --sparkle-weight .68 --bevel --rendered-glass --medium .65 \
        --pulse --chroma 3.5 --profile 1.65 --stability 1.55 --moderate "$@"
}

parents=${RILL_PARENTS:-rill/work}
train_crest() {
    local name=$1
    shift
    train_variant "$name" crest 16337 .00016 --instant-target --rigid --dye "$@"
}
