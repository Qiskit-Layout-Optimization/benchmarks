#!/usr/bin/env bash
set -u
NH=targets/ibm_rensselaer-20261123.json
COMMON="--algorithms vf2,glasgow,vf3 --modes initial,post --validate --workers 8"
for SEED in 42 43 44 45 46; do
  R=results/final-seed$SEED
  python -m routing_benchmark.runner --target-snapshot $NH --sizes 10,20,30,40,60,80,100 --team-suite full \
    $COMMON --case-timeout 90 --compiler-seed $SEED --output $R-nighthawk
  python -m routing_benchmark.runner --target-snapshot $NH --dataset-profiles data/mendeley-inventory.json \
    $COMMON --case-timeout 90 --compiler-seed $SEED --output $R-nighthawk-mendeley
  python -m routing_benchmark.runner --synthetic-heavy-hex 11 --team-suite full \
    $COMMON --case-timeout 90 --compiler-seed $SEED --output $R-heavyhex11
  python -m routing_benchmark.runner --synthetic-heavy-hex 21 \
    $(python -m routing_benchmark.third_party list | sed 's/^/--circuit /') \
    $COMMON --case-timeout 300 --compiler-seed $SEED --output $R-qasmbench-hh21
  for D in $R-*; do python -m routing_benchmark.analyze $D > $D/analyze.out; done
done
