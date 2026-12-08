#!/bin/bash
# Train and evaluate one row of the paper on one stream with one seed.
#
#   bash scripts/run.sh <stream> <row> <seed> [gpu]
#
#   stream: vg (Amazon Video Games, blocks 0-3) | movies (Amazon Movies & TV, blocks 0-5)
#   row:    retrain ft replay2 replay10 ader2 ader10 raie cstrec l2p4rec        (main tables)
#           nopool oneprompt random                                           (ablation of the prompt pool)
#           id_nopool id_pool                                                 (L2P4Rec with ID item vectors)
#           lm_ft lm_replay2 lm_replay10 lm_ader2 lm_ader10 lm_raie lm_cstrec    (comparison methods with language item vectors)
#
# Extra options for main.py (for example another --out_lr) can be given in the environment variable EXTRA_ARGS.
# Output: results/<stream>/<row>/log_rs<seed>.txt and cl_result_rs<seed>.csv.
# The block-0 model is trained by the first run that needs it and stored in results/<stream>/block0/;
# later runs with the same seed and the same kind of item vectors load it.
set -e
cd "$(dirname "$0")/.."
stream=$1; row=$2; seed=$3; gpu=${4:-0}
PY=${PYTHON:-python}

if [ "$stream" = vg ]; then
  DATA="--data amazon_vg_gts --num_block 4"; Z=${Z_VG:-data/Z_vg.npy}
  ID_OPTS=""; LM_OPTS=""; CST_OPTS=""                       # defaults: 2 heads, 2 negatives, dropout 0.1
  B2=316; B10=1580                                            # 2% and 10% of all training sequences
elif [ "$stream" = movies ]; then
  DATA="--data amazon_movies_gts --num_block 6"; Z=${Z_MOVIES:-data/Z_movies.npy}
  ID_OPTS="--num_train_neg 1 --num_heads 1 --dropout_rate 0.5"
  LM_OPTS="--num_train_neg 1 --num_heads 1 --dropout_rate 0.2"
  CST_OPTS="--num_train_neg 1"
  B2=3089; B10=15443
else
  echo "unknown stream: $stream"; exit 1
fi

OUT=results/$stream/$row; D0=results/$stream/block0; mkdir -p $OUT $D0
ID="$ID_OPTS --d0_ckpt $D0/id_rs$seed.pt"                     # ID item vectors (comparison methods)
LM="--lm_emb $Z $LM_OPTS --d0_ckpt $D0/lm_rs$seed.pt"         # language-model item representation
L2P="--CL L2P --untie_output --l2p_top_k 1 --l2p_prompt_len 2"

case $row in
  retrain)   ARGS="--CL Replay --replay_total 100000000 --retrain_d0 $ID";;
  ft)        ARGS="--CL none $ID";;
  replay2)   ARGS="--CL Replay --replay_total $B2 $ID";;
  replay10)  ARGS="--CL Replay --replay_total $B10 $ID";;
  ader2)     ARGS="--CL ADER --ader_exemplar_size $B2 $ID";;
  ader10)    ARGS="--CL ADER --ader_exemplar_size $B10 $ID";;
  raie)      ARGS="--CL RAIE --replay_total 100000000 $ID";;
  cstrec)    ARGS="--model CSTRec --CL CSTRec --use_csn --update --PKA --lr 0.001 --reg 5e-6 --dropout_rate 0.05 --matching_loss_lambda 1e-4 --num_PKA_neighbor 25 --num_C 5 --C_length 10 --num_H 5 --H_length 10 --cst_drop_test_ctx $CST_OPTS";;
  l2p4rec)   ARGS="$L2P --l2p_pool_size 4 --freeze_new_items $LM";;
  nopool)    ARGS="--CL none --freeze_after_d0 --freeze_new_items --untie_output $LM";;
  oneprompt) ARGS="$L2P --l2p_pool_size 1 --freeze_new_items $LM";;
  random)    ARGS="$L2P --l2p_pool_size 4 --l2p_random_select --freeze_new_items $LM";;
  id_nopool) ARGS="--CL none --freeze_after_d0 --untie_output $ID";;
  id_pool)   ARGS="$L2P --l2p_pool_size 4 $ID";;
  # the main-table rows with the language-model item representation in place of the ID item vectors
  lm_ft)       ARGS="--CL none $LM";;
  lm_replay2)  ARGS="--CL Replay --replay_total $B2 $LM";;
  lm_replay10) ARGS="--CL Replay --replay_total $B10 $LM";;
  lm_ader2)    ARGS="--CL ADER --ader_exemplar_size $B2 $LM";;
  lm_ader10)   ARGS="--CL ADER --ader_exemplar_size $B10 $LM";;
  lm_raie)     ARGS="--CL RAIE --replay_total 100000000 $LM";;
  lm_cstrec)   ARGS="--model CSTRec --CL CSTRec --use_csn --update --PKA --cst_drop_test_ctx --lm_emb $Z $CST_OPTS";;   # CSTRec's default settings
  *) echo "unknown row: $row"; exit 1;;
esac

CMD="$PY -u main.py $DATA $ARGS $EXTRA_ARGS --random_seed $seed --device 0 --cl_result_save_path $OUT/cl_result_rs$seed.csv"
echo "[CMD] $CMD" > $OUT/log_rs$seed.txt
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu $CMD >> $OUT/log_rs$seed.txt 2>&1
