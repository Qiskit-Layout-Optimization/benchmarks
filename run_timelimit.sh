#!/usr/bin/env bash
# Rerun of run_idle.sh after installing the plugin build with the Glasgow time limit + VF2 fallback.
# Case timeouts are doubled: on a timeout Glasgow now hands over to VF2, which still needs its own time.
# Nighthawk uses the snapshot with T1/T2 added; heavy-hex targets already carry T1/T2.
# Environment: SEEDS (default "42 43 44 45 46"), WORKERS (default 8), RESULTS_DIR (default ./results).
set -u
NH=targets/ibm_rensselaer-20261123-coherence.json
OUT="${RESULTS_DIR:-$PWD/results}"
COMMON="--algorithms vf2,glasgow,vf3 --modes initial,post --validate --workers ${WORKERS:-8}"
for SEED in ${SEEDS:-42 43 44 45 46}; do
  R=$OUT/tl-seed$SEED
  python -m routing_benchmark.runner --target-snapshot $NH --sizes 10,20,30,40,60,80,100 --team-suite full \
    $COMMON --case-timeout 180 --compiler-seed $SEED --output $R-nighthawk
  python -m routing_benchmark.runner --target-snapshot $NH --dataset-profiles data/mendeley-inventory.json \
    $COMMON --case-timeout 180 --compiler-seed $SEED --output $R-nighthawk-mendeley
  python -m routing_benchmark.runner --synthetic-heavy-hex 11 --team-suite full \
    $COMMON --case-timeout 180 --compiler-seed $SEED --output $R-heavyhex11
  python -m routing_benchmark.runner --synthetic-heavy-hex 21 \
    $(python -m routing_benchmark.third_party list | sed 's/^/--circuit /') \
    $COMMON --case-timeout 600 --compiler-seed $SEED --output $R-qasmbench-hh21
done
for S in nighthawk nighthawk-mendeley heavyhex11 qasmbench-hh21; do
  python -m routing_benchmark.aggregate $OUT/tl-seed4?-$S --output $OUT/tl-aggregate-$S > $OUT/tl-aggregate-$S.txt 2>&1
done
echo TIMELIMIT_RERUN_DONE
