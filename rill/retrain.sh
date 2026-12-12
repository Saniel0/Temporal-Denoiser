#!/usr/bin/env bash
# Replay the published final stages using the exact frozen parents and teacher.
set -euo pipefail
: "${RUN:?Choose a new results directory}"
: "${BANK:?Prepare the long windows and six luminous clips first}"
export RILL_PARENTS="$RUN/parents"
test -s "$BANK/luminous/ready.json" && test -s "$BANK/guides.json" || exit 1
mkdir -p "$(dirname "$RUN")"
mkdir "$RUN" "$RILL_PARENTS"
python -m rill.corpus --weights
cp results/weights/rill/initializers/{crest,linen}.pt results/weights/rill/fresco.pt "$RILL_PARENTS/"
for name in fresco atrium lattice glint; do
    bash rill/full_grid.sh "$name"
done
bash rill/thin.sh linen
for name in gauze wick; do
    bash rill/clarity.sh "$name" linen
done
