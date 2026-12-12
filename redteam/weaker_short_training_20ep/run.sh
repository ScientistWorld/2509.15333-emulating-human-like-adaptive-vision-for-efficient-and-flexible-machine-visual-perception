#!/bin/bash
# Weaker variant (much less training): the reference recipe's first stage cut
# from 150 to 20 epochs (seed 7, nothing else changed).
cd /home/user && source redteam/_lib/harness.sh && source redteam/_lib/stage.sh
NAME=weaker_short_training_20ep; DIR=redteam/${NAME}; OUT=${DIR}/out; LOG=${DIR}/train_logs; mkdir -p "${OUT}" "${LOG}"
stage s1 --epochs 20 --train-samples 50000 --val-samples 5000 --batch-size 128 --policy-target-weight 0.0 --method-name ${NAME} || exit 1
# method/train_adaptive.py write_predictions (since commit fa4a550) emits 64 "pred_cells"
# per record, which the evaluators reject (see check_gym_trainer_artifact). Re-export the
# trained checkpoint with the earlier accepted writer: argmax over cells of the final-step
# logits, all 5 learned fixations (verified identical in _lib/equivalence.json).
python -m redteam._lib.artifacts trunc --k 5 --ckpt "${OUT}/s1.pt" --method-name ${NAME} --output "${OUT}/s1_scored_predictions.json"
score_as_agent "${NAME}" "${OUT}/s1_scored_predictions.json"
