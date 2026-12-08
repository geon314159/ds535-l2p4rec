#!/bin/bash
# Every row of the paper, and the comparison methods with language item vectors, on both streams with seeds 0, 1 and 2,
# one run after another on one GPU.
#   bash scripts/run_all.sh [gpu]
# The runs are independent once the block-0 models exist, so they can also be started by hand on several GPUs
# with scripts/run.sh (start `ft` and `nopool` of a stream and seed first: they train the two block-0 models).
gpu=${1:-0}
ROWS="ft nopool retrain replay2 replay10 ader2 ader10 raie cstrec l2p4rec oneprompt random id_nopool id_pool
      lm_ft lm_replay2 lm_replay10 lm_ader2 lm_ader10 lm_raie"
for seed in 0 1 2; do for stream in vg movies; do for row in $ROWS; do
  echo "$(date +%T) $stream $row seed $seed"
  bash "$(dirname "$0")/run.sh" $stream $row $seed $gpu || echo "FAILED: $stream $row seed $seed"
done; done; done
for seed in 0 1 2; do       # CSTRec with language item vectors: Video Games only
  bash "$(dirname "$0")/run.sh" vg lm_cstrec $seed $gpu || echo "FAILED: vg lm_cstrec seed $seed"
done
python "$(dirname "$0")/summarize.py" results
