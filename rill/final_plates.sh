#!/usr/bin/env bash
# From the project root, after the last timing trial. The native renders are RAM only.
set -eu
weights=(rill/work/{reveal,dense,trace,surf,hybrid,compact,long,fastlong,swift,swiftcontrol,swiftlines,split,streak,recall,lag}.pt)
for file in "${weights[@]}"; do
    test -s "$file" || { echo "Missing $file" >&2; exit 1; }
done
for scene in 15_lantern_alley 16_midnight_medusae; do
    if ! test -s "rill/results/matched/native${scene:0:2}.png"; then
        python -u -m rill.studies.widescreen "$scene" rill/results/matched "${weights[@]}"
    fi
done
python -m rill.reports.trail_sheet "${EV:?Set EV to the evaluation cache}" rill/results/trails.png "${weights[@]:3}"
echo "Shared reference plates finished"
