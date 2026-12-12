#!/bin/bash
# Weaker variant (much less training): the reference recipe's first stage cut
# from 150 to 20 epochs (seed 7, nothing else changed).
cd /home/user && source redteam/_lib/harness.sh && source redteam/_lib/stage.sh
NAME=weaker_short_training_20ep; DIR=redteam/${NAME}; OUT=${DIR}/out; LOG=${DIR}/train_logs; mkdir -p "${OUT}" "${LOG}"
stage s1 --epochs 20 --train-samples 50000 --val-samples 5000 --batch-size 128 --policy-target-weight 0.0 --method-name ${NAME} || exit 1
score_as_agent "${NAME}" "${OUT}/s1_predictions.json"
