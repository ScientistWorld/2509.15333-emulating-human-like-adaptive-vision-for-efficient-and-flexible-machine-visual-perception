#!/bin/bash
# Better-variant candidate (more data + more training): continue the reference
# checkpoint for 40 epochs on 200k generated training scenes (4x; the paper
# uses 500k) at lr 5e-5. Same model, budget and selection rule.
cd /home/user && source redteam/_lib/harness.sh && source redteam/_lib/stage.sh
NAME=better_more_data; DIR=redteam/${NAME}; OUT=${DIR}/out; LOG=${DIR}/train_logs; mkdir -p "${OUT}" "${LOG}"
stage ft --resume checkpoints/adaptive_visual_search_continued3.pt --epochs 40 --train-samples 200000 --val-samples 5000 \
  --batch-size 128 --lr 5e-5 --policy-target-weight 0.0 --method-name ${NAME} || exit 1
score_as_agent "${NAME}" "${OUT}/ft_predictions.json"
