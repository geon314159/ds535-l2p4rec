#!/bin/bash
# Every row of the paper on both streams with seeds 0, 1 and 2, one run after another on one GPU.
#   bash scripts/run_all.sh [gpu]
# The runs are independent once the block-0 models exist, so they can also be started by hand on several GPUs
# with scripts/run.sh (start `ft` and `nopool` of a stream and seed first: they train the two block-0 models).
gpu=${1:-0}
ROWS="ft nopool retrain replay2 replay10 ader2 ader10 raie cstrec l2p4rec oneprompt random id_nopool id_pool"
for seed in 0 1 2; do for stream in vg movies; do for row in $ROWS; do
  echo "$(date +%T) $stream $row seed $seed"
  bash "$(dirname "$0")/run.sh" $stream $row $seed $gpu || echo "FAILED: $stream $row seed $seed"
done; done; done
python "$(dirname "$0")/summarize.py" results
