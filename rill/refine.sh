#!/usr/bin/env bash
# Reproduce a subset of the full-resolution follow-ups from the project root.
# RUN is a fresh output directory. Parents come from this run or rill/work.
set -euo pipefail
: "${RUN:?Set RUN to an output directory}"
: "${BANK:?Set BANK to the prepared long windows}"
test -s "$BANK/ready.json" || { echo "Missing long windows" >&2; exit 1; }
if (( $# == 0 )); then
    set -- prism facet relit span relief glide veil arc silk glaze
fi

historical=()
if [[ ! -s "$BANK/guides.json" ]]; then historical+=(--flow-repairs "$RUN/flow_repairs.npz"); fi
for name in "$@"; do
    steps=2400
    length=20
    lr=.00028
    flags=()
    case "$name" in
        prism|facet)
            parent=recall
            seed=8135
            if [[ "$name" == facet ]]; then flags+=(--facet); fi
            ;;
        relit|span)
            parent=prism
            seed=5471
            steps=3200
            flags+=(--sparse --boundaries)
            if [[ "$name" == span ]]; then flags+=(--span); fi
            ;;
        relief)
            parent=prism
            seed=8585
            flags+=(--flutes --boundaries)
            ;;
        glide|veil|arc)
            parent=relief
            seed=9391
            lr=.00022
            flags+=(--flutes --boundaries --glide)
            if [[ "$name" != glide ]]; then flags+=(--layered); fi
            if [[ "$name" == arc ]]; then flags+=(--arc); fi
            ;;
        silk|glaze|lustre|glazeflow|rim|chisel)
            parent=veil
            seed=14933
            lr=.00017
            flags+=(--flutes --boundaries --glide --layered --silk)
            if [[ "$name" != silk ]]; then flags+=(--sparkle-weight .68 --bevel); fi
            if [[ "$name" == lustre || "$name" == rim ]]; then flags+=(--rendered-glass); fi
            if [[ "$name" == rim ]]; then flags+=(--rim); fi
            if [[ "$name" == chisel ]]; then flags+=(--host-bank --medium 2.25); fi
            if [[ "$name" == glazeflow || "$name" == chisel ]]; then flags+=("${historical[@]}"); fi
            ;;
        crest|crestcontrol|ripple|weft|calm|tide|ledge|inlay|bezel)
            parent=lustre
            seed=25143
            steps=1600
            lr=.00012
            flags+=(--host-bank --flutes --boundaries --glide --layered --silk --sparkle-weight .68 --bevel --rendered-glass "${historical[@]}")
            if [[ "$name" != crestcontrol ]]; then flags+=(--medium .65); fi
            if [[ "$name" == ripple ]]; then flags+=(--cubic); fi
            if [[ "$name" == weft ]]; then flags+=(--overlap); fi
            if [[ "$name" == tide || "$name" == calm ]]; then flags+=(--pulse --lag --chroma 3.5); fi
            if [[ "$name" == tide ]]; then flags+=(--tide); fi
            if [[ "$name" == ledge || "$name" == inlay || "$name" == bezel ]]; then flags+=(--profile 1.65); fi
            if [[ "$name" == inlay || "$name" == bezel ]]; then flags+=(--modulated); fi
            if [[ "$name" == bezel ]]; then flags+=(--cubic); fi
            ;;
        brook|still|haven)
            parent=calm
            if [[ "$name" == haven ]]; then parent=tide; fi
            seed=37508
            steps=1600
            length=32
            lr=.00010
            flags+=(--host-bank --flutes --boundaries --glide --layered --silk --sparkle-weight .68 --bevel --rendered-glass "${historical[@]}" --medium .65 --pulse --lag --chroma 3.5)
            if [[ "$name" != brook ]]; then flags+=(--stability 6.0); fi
            ;;
        cove|shoal|strand|pigment|etch|tint|anchor|keel|splice)
            parent=calm
            seed=45417
            steps=1600
            length=24
            lr=.00018
            flags+=(--host-bank --flutes --boundaries --glide --layered --silk --sparkle-weight .68 --bevel --rendered-glass "${historical[@]}" --medium .65 --pulse --lag --chroma 3.5 --profile 1.65 --stability 1.55)
            if [[ "$name" == shoal ]]; then flags+=(--surface prior); fi
            if [[ "$name" == strand ]]; then flags+=(--surface display); fi
            if [[ "$name" == pigment || "$name" == tint ]]; then flags+=(--pigment); fi
            if [[ "$name" == etch || "$name" == tint ]]; then flags+=(--dye); fi
            if [[ "$name" == anchor ]]; then flags+=(--registration key --pigment); fi
            if [[ "$name" == keel ]]; then flags+=(--registration shift --pigment); fi
            if [[ "$name" == splice ]]; then flags+=(--registration both --pigment); fi
            ;;
        cliff|mesa|flint|amber|ochre|topaz|sieve|lattice|mosaic|forge|vault|kiln)
            test -s "$BANK/guides.json" || { echo "Use a corrected training bank" >&2; exit 1; }
            parent=crest
            seed=16337
            steps=1600
            length=24
            lr=.00016
            flags+=(--host-bank --flutes --boundaries --glide --layered --silk --sparkle-weight .68 --bevel --rendered-glass --medium .65 --pulse --chroma 3.5 --profile 1.65 --stability 1.55 --moderate)
            case "$name" in
                amber|ochre|topaz|sieve|lattice|mosaic|forge|vault|kiln) flags+=(--instant-target) ;;
                *) flags+=(--lag) ;;
            esac
            if [[ "$name" != cliff ]]; then flags+=(--rigid); fi
            if [[ "$name" == flint || "$name" == topaz ]]; then flags+=(--transport); fi
            case "$name" in
                ochre|topaz|sieve|lattice|mosaic|forge|vault|kiln) flags+=(--dye) ;;
            esac
            case "$name" in
                sieve) flags+=(--correspondence taps) ;;
                lattice) flags+=(--correspondence moments) ;;
                mosaic) flags+=(--correspondence local) ;;
                forge) flags+=(--capacity native) ;;
                vault) flags+=(--capacity context) ;;
                kiln) flags+=(--capacity native --correspondence taps) ;;
            esac
            ;;
        *) echo "Unknown model $name" >&2; exit 1 ;;
    esac
    weights="$RUN/$parent/best.pt"
    if [[ ! -s "$weights" ]]; then weights="rill/work/$parent.pt"; fi
    test -s "$weights" || { echo "Missing parent $parent" >&2; exit 1; }
    test ! -e "$RUN/$name" || { echo "Existing run $RUN/$name" >&2; exit 1; }
    python -u -m rill.train --out "$RUN/$name" --resume "$weights" \
        --steps "$steps" --seed "$seed" --bank "$BANK" --rotate "$((steps/2))" \
        --interval "$((steps/4))" --lr "$lr" --length "$length" --batch 4 \
        --palette --color-loss --relight --lines --materials "${flags[@]}"
done
