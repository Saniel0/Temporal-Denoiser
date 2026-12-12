# Experiment register

Every trained Rill candidate in the [corrected 16-scene comparison](results/repaired/latest.csv) is included, including both failed engine exports. Read the [lessons and negative results](lessons.md) before comparing the numbers. The [budget table](results/by_budget.csv) adds tracked edges, lighting bias and glass detail. The [shortlist](shortlist.md) explains the choices.

Each model name opens its validation history. Steady used a separate calibration sweep. The first column of numbers is the update with the lowest recorded objective, followed by the last update. Objectives and parents changed throughout the study. Use these steps within a run. Timing uses the larger of two 1080p FP16 engine p95 measurements. Blank timing on a control means there was no matched engine run. Contrast is the signed strong-edge transfer on the corrected 1-spp suite. Grain, mottle and pulse are lower-is-better diagnostics. Low pulse can coexist with motion trails.

| Model | Study | Best / last | p95 ms | Contrast | Grain | Mottle | Pulse p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| ReLAX | Control | — | — | 0.72577 | 0.03742 | 0.01905 | 0.02140 |
| RR | Control | — | — | 0.77313 | 0.03475 | 0.01635 | 0.01287 |
| [rill](results/training.jsonl) | [First architectures](docs/findings.md) | 6000 / 6000 | 2.604 | 0.58099 | 0.03702 | 0.02225 | 0.03508 |
| [steady](results/feedback/calibration.csv) | [First architectures](docs/findings.md) | — | 2.659 | 0.54921 | 0.03703 | 0.02328 | 0.01793 |
| [reveal](results/reveal/training.jsonl) | [First architectures](docs/findings.md) | 3000 / 3000 | 2.780 | 0.60087 | 0.03695 | 0.02205 | 0.01881 |
| [fine](results/fine/training.jsonl) | [First architectures](docs/findings.md) | 2500 / 2500 | 3.065 | 0.61587 | 0.03682 | 0.02206 | 0.01997 |
| [pixel](results/pixel/training.jsonl) | [First architectures](docs/findings.md) | 2500 / 2500 | 3.745 | 0.61299 | 0.03715 | 0.02219 | 0.02016 |
| [dense](results/dense/training.jsonl) | [First architectures](docs/findings.md) | 2500 / 2500 | 5.262 | 0.64062 | 0.03645 | 0.02026 | 0.01869 |
| [trace](results/trace/training.jsonl) | [First architectures](docs/findings.md) | 3000 / 3000 | 4.468 | 0.63889 | 0.03709 | 0.02229 | 0.01808 |
| [surf](results/surf/training.jsonl) | [Native RGB](docs/overnight.md) | 3000 / 3000 | 6.683 | 0.64814 | 0.03828 | 0.02249 | 0.01649 |
| [hybrid](results/hybrid/training.jsonl) | [Native RGB](docs/overnight.md) | 10000 / 10000 | 6.835 | 0.68677 | 0.03718 | 0.02145 | 0.02220 |
| [compact](results/compact/training.jsonl) | [Native RGB](docs/overnight.md) | 10000 / 10000 | 4.878 | 0.69047 | 0.03707 | 0.02056 | 0.01957 |
| [fastlong](results/fastlong/training.jsonl) | [Native RGB](docs/overnight.md) | 16000 / 16000 | 4.858 | 0.71324 | 0.03654 | 0.02029 | 0.02165 |
| [long](results/long/training.jsonl) | [Native RGB](docs/overnight.md) | 18000 / 20000 | 6.886 | 0.70676 | 0.03683 | 0.02052 | 0.02288 |
| [swift](results/swift/training.jsonl) | [Native RGB](docs/overnight.md) | 8000 / 8000 | 3.400 | 0.67394 | 0.03707 | 0.02096 | 0.02142 |
| [swiftcontrol](results/swiftcontrol/training.jsonl) | [Native RGB](docs/overnight.md) | 4000 / 4000 | 3.409 | 0.66916 | 0.03692 | 0.02060 | 0.01920 |
| [swiftlines](results/swiftlines/training.jsonl) | [Native RGB](docs/overnight.md) | 4000 / 4000 | 3.445 | 0.68039 | 0.03718 | 0.02074 | 0.01981 |
| [split](results/split/training.jsonl) | [Native RGB](docs/overnight.md) | 4000 / 4000 | 4.184 | 0.68080 | 0.03722 | 0.02070 | 0.01949 |
| [lag](results/lag/training.jsonl) | [Native RGB](docs/overnight.md) | 4000 / 4000 | 3.416 | 0.68047 | 0.03724 | 0.02068 | 0.01977 |
| [streak](results/streak/training.jsonl) | [Native RGB](docs/overnight.md) | 5000 / 6000 | 4.229 | 0.69053 | 0.03742 | 0.02108 | 0.02217 |
| [recall](results/recall/training.jsonl) | [Native RGB](docs/overnight.md) | 4000 / 4000 | 3.435 | 0.68344 | 0.03715 | 0.02059 | 0.01973 |
| [prism](results/prism/training.jsonl) | [Optical detail](docs/optics.md) | 1800 / 2400 | 3.482 | 0.69279 | 0.03706 | 0.02013 | 0.01926 |
| [facet](results/facet/training.jsonl) | [Optical detail](docs/optics.md) | 1800 / 2400 | 4.233 | 0.69310 | 0.03708 | 0.02010 | 0.01924 |
| [relit](results/relit/training.jsonl) | [Optical detail](docs/optics.md) | 3200 / 3200 | 3.505 | 0.67856 | 0.03675 | 0.02009 | 0.01738 |
| [span](results/span/training.jsonl) | [Optical detail](docs/optics.md) | 3200 / 3200 | 3.771 | 0.67921 | 0.03674 | 0.02007 | 0.01719 |
| [relief](results/relief/training.jsonl) | [Optical detail](docs/optics.md) | 1800 / 2400 | 3.491 | 0.67838 | 0.03719 | 0.02067 | 0.01922 |
| [glide](results/glide/training.jsonl) | [Optical detail](docs/optics.md) | 2400 / 2400 | 3.584 | 0.67384 | 0.03735 | 0.02083 | 0.01817 |
| [veil](results/veil/training.jsonl) | [Optical detail](docs/optics.md) | 2400 / 2400 | 3.473 | 0.68844 | 0.03763 | 0.02105 | 0.01875 |
| [arc](results/arc/training.jsonl) | [Optical detail](docs/optics.md) | 2400 / 2400 | 3.885 | 0.69030 | 0.03754 | 0.02099 | 0.01888 |
| [silk](results/silk/training.jsonl) | [Optical detail](docs/optics.md) | 1800 / 2400 | 3.600 | 0.68060 | 0.03729 | 0.02086 | 0.01865 |
| [glaze](results/glaze/training.jsonl) | [Optical detail](docs/optics.md) | 2400 / 2400 | 3.416 | 0.68500 | 0.03733 | 0.02088 | 0.01873 |
| [glazeflow](results/glazeflow/training.jsonl) | [Glass and geometry](docs/motion.md) | 2400 / 2400 | 3.457 | 0.68410 | 0.03733 | 0.02087 | 0.01871 |
| [lustre](results/lustre/training.jsonl) | [Glass and geometry](docs/motion.md) | 2400 / 2400 | 3.485 | 0.66115 | 0.03733 | 0.02105 | 0.01863 |
| [rim](results/rim/training.jsonl) | [Glass and geometry](docs/motion.md) | 2400 / 2400 | 4.489 | 0.66284 | 0.03735 | 0.02105 | 0.01865 |
| [crest](results/crest/training.jsonl) | [Contrast](docs/contrast.md) | 1200 / 1600 | 3.421 | 0.67535 | 0.03745 | 0.02099 | 0.01932 |
| [crestcontrol](results/crestcontrol/training.jsonl) | [Contrast](docs/contrast.md) | 1200 / 1600 | 3.491 | 0.66016 | 0.03732 | 0.02098 | 0.01852 |
| [chisel](results/chisel/training.jsonl) | [Contrast](docs/contrast.md) | 2400 / 2400 | 3.534 | 0.70210 | 0.03768 | 0.02083 | 0.02053 |
| [calm](results/calm/training.jsonl) | [Memory and lag](docs/lighting.md) | 1200 / 1600 | 3.499 | 0.67269 | 0.03753 | 0.02094 | 0.01912 |
| [tide](results/tide/training.jsonl) | [Memory and lag](docs/lighting.md) | 1200 / 1600 | 3.868 | 0.66841 | 0.03822 | 0.02200 | 0.02099 |
| [weft](results/weft/training.jsonl) | [Memory and lag](docs/lighting.md) | 1200 / 1600 | 3.695 | 0.67496 | 0.03744 | 0.02101 | 0.01932 |
| [haven](results/haven/training.jsonl) | [Memory and lag](docs/lighting.md) | 800 / 1600 | 3.887 | 0.64532 | 0.03774 | 0.02367 | 0.01350 |
| [brook](results/brook/training.jsonl) | [Memory and lag](docs/lighting.md) | 800 / 1600 | 3.548 | 0.67074 | 0.03745 | 0.02080 | 0.01823 |
| [still](results/still/training.jsonl) | [Memory and lag](docs/lighting.md) | 800 / 1600 | 3.532 | 0.64581 | 0.03782 | 0.02370 | 0.01367 |
| [amber](results/amber/training.jsonl) | [Memory and lag](docs/lighting.md) | 1200 / 1600 | 3.526 | 0.66624 | 0.03720 | 0.02057 | 0.01761 |
| [mesa](results/mesa/training.jsonl) | [Memory and lag](docs/lighting.md) | 1200 / 1600 | 3.547 | 0.67276 | 0.03752 | 0.02080 | 0.01788 |
| [topaz](results/topaz/training.jsonl) | [Memory and lag](docs/lighting.md) | 1200 / 1600 | 4.834 | 0.67168 | 0.03722 | 0.02056 | 0.01750 |
| [ripple](results/ripple/training.jsonl) | [Memory and lag](docs/lighting.md) | 1200 / 1600 | failed | 0.69661 | 0.03779 | 0.02106 | 0.01955 |
| [ledge](results/ledge/training.jsonl) | [Edges](docs/edges.md) | 1200 / 1600 | 3.532 | 0.67250 | 0.03739 | 0.02097 | 0.01938 |
| [cove](results/cove/training.jsonl) | [Edges](docs/edges.md) | 1600 / 1600 | 3.549 | 0.66433 | 0.03743 | 0.02151 | 0.01636 |
| [cliff](results/cliff/training.jsonl) | [Edges](docs/edges.md) | 1200 / 1600 | 3.556 | 0.66704 | 0.03747 | 0.02087 | 0.01811 |
| [pigment](results/pigment/training.jsonl) | [Edges](docs/edges.md) | 1600 / 1600 | 3.609 | 0.66604 | 0.03742 | 0.02151 | 0.01618 |
| [inlay](results/inlay/training.jsonl) | [Edges](docs/edges.md) | 1200 / 1600 | 3.895 | 0.67370 | 0.03737 | 0.02098 | 0.01939 |
| [etch](results/etch/training.jsonl) | [Edges](docs/edges.md) | 1600 / 1600 | 4.018 | 0.66479 | 0.03742 | 0.02147 | 0.01619 |
| [tint](results/tint/training.jsonl) | [Edges](docs/edges.md) | 1600 / 1600 | 4.019 | 0.66799 | 0.03739 | 0.02149 | 0.01602 |
| [flint](results/flint/training.jsonl) | [Edges](docs/edges.md) | 1200 / 1600 | 4.394 | 0.67305 | 0.03751 | 0.02077 | 0.01782 |
| [keel](results/keel/training.jsonl) | [Edges](docs/edges.md) | 1600 / 1600 | 4.431 | 0.66613 | 0.03734 | 0.02154 | 0.01621 |
| [anchor](results/anchor/training.jsonl) | [Edges](docs/edges.md) | 1600 / 1600 | 4.841 | 0.66725 | 0.03744 | 0.02152 | 0.01619 |
| [splice](results/splice/training.jsonl) | [Edges](docs/edges.md) | 1600 / 1600 | 5.342 | 0.66740 | 0.03735 | 0.02154 | 0.01623 |
| [strand](results/strand/training.jsonl) | [Edges](docs/edges.md) | 1600 / 1600 | 5.390 | 0.65444 | 0.03740 | 0.02182 | 0.01706 |
| [shoal](results/shoal/training.jsonl) | [Edges](docs/edges.md) | 1600 / 1600 | 5.669 | 0.66329 | 0.03726 | 0.02154 | 0.01639 |
| [bezel](results/bezel/training.jsonl) | [Edges](docs/edges.md) | 1200 / 1600 | failed | 0.69606 | 0.03768 | 0.02102 | 0.01962 |
| [pace](results/pace/training.jsonl) | [Flow](docs/motion_inputs.md) | 1200 / 1600 | 4.593 | 0.67102 | 0.03721 | 0.02057 | 0.01754 |
| [orbit](results/orbit/training.jsonl) | [Flow](docs/motion_inputs.md) | 1200 / 1600 | 4.760 | 0.67097 | 0.03719 | 0.02057 | 0.01750 |
| [shear](results/shear/training.jsonl) | [Flow](docs/motion_inputs.md) | 1200 / 1600 | 4.888 | 0.67097 | 0.03720 | 0.02057 | 0.01751 |
| [glint](results/glint/training.jsonl) | [Capacity](docs/capacity.md) | 1200 / 1600 | 3.995 | 0.67227 | 0.03712 | 0.02061 | 0.01764 |
| [ochre](results/ochre/training.jsonl) | [Capacity](docs/capacity.md) | 1200 / 1600 | 4.053 | 0.67206 | 0.03720 | 0.02056 | 0.01753 |
| [lattice](results/lattice/training.jsonl) | [Capacity](docs/capacity.md) | 1200 / 1600 | 5.111 | 0.68742 | 0.03718 | 0.02060 | 0.01894 |
| [mosaic](results/mosaic/training.jsonl) | [Capacity](docs/capacity.md) | 1200 / 1600 | 5.288 | 0.67227 | 0.03722 | 0.02057 | 0.01761 |
| [vault](results/vault/training.jsonl) | [Capacity](docs/capacity.md) | 1200 / 1600 | 6.505 | 0.67423 | 0.03720 | 0.02056 | 0.01753 |
| [sieve](results/sieve/training.jsonl) | [Capacity](docs/capacity.md) | 1200 / 1600 | 7.046 | 0.70065 | 0.03762 | 0.02078 | 0.01994 |
| [linen](results/linen/training.jsonl) | [Capacity](docs/capacity.md) | 1600 / 1600 | 9.021 | 0.67512 | 0.03889 | 0.02432 | 0.02692 |
| [atrium](results/atrium/training.jsonl) | [Capacity](docs/capacity.md) | 1200 / 1600 | 12.243 | 0.69671 | 0.03720 | 0.02140 | 0.01949 |
| [forge](results/forge/training.jsonl) | [Capacity](docs/capacity.md) | 1600 / 1600 | 21.333 | 0.67621 | 0.03721 | 0.02041 | 0.01770 |
| [kiln](results/kiln/training.jsonl) | [Capacity](docs/capacity.md) | 1600 / 1600 | 25.125 | 0.69358 | 0.03741 | 0.02056 | 0.01945 |
| [fresco](results/fresco/training.jsonl) | [Capacity](docs/capacity.md) | 1600 / 1600 | 26.859 | 0.70172 | 0.03683 | 0.02069 | 0.02056 |
| [gauze](results/gauze/training.jsonl) | [Light sources](docs/walls.md) | 1600 / 1600 | 9.013 | 0.68073 | 0.03835 | 0.02297 | 0.02246 |
| [wick](results/wick/training.jsonl) | [Light sources](docs/walls.md) | 1600 / 1600 | 9.033 | 0.67878 | 0.03870 | 0.02333 | 0.02283 |
