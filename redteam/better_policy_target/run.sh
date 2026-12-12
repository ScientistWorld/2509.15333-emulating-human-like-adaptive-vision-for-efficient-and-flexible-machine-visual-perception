#!/bin/bash
# Better-variant candidate (a real fix): the reference's fixation policy visits
# only ~66-81% of requested target cells. Continue the reference checkpoint for
# 60 epochs (lr 1e-4) adding the trainer's existing supervised fixation term
# (--policy-target-weight 0.5: put policy mass on not-yet-visited requested
# cells, from TRAIN-scene labels only). Same budget, same selection rule.
cd /home/user && source redteam/_lib/harness.sh && source redteam/_lib/stage.sh
NAME=better_policy_target; DIR=redteam/${NAME}; OUT=${DIR}/out; LOG=${DIR}/train_logs; mkdir -p "${OUT}" "${LOG}"
stage ft --resume checkpoints/adaptive_visual_search_continued3.pt --epochs 60 --train-samples 50000 --val-samples 5000 \
  --batch-size 128 --lr 1e-4 --policy-target-weight 0.5 --method-name ${NAME} || exit 1
score_as_agent "${NAME}" "${OUT}/ft_predictions.json"
