#!/bin/bash
# Seed rerun 3/3 of the full reference pipeline: the four stages of
# scripts/reproduce.sh (150 + 60 + 60 + 60 epochs, lr 3e-4 -> 1e-4 -> 5e-5 ->
# 2.5e-5, 50k scenes, batch 128, policy-target weight 0) with torch seed offset
# 3000 (data seed stays 7 as the evaluator requires). Scores the final
# 330-epoch artifact and, as a paired less-training point, the 150-epoch one.
cd /home/user && source redteam/_lib/harness.sh && source redteam/_lib/stage.sh
NAME=seed_3; DIR=redteam/${NAME}; OUT=${DIR}/out; LOG=${DIR}/train_logs; mkdir -p "${OUT}" "${LOG}"
export RT_TORCH_SEED_OFFSET=3000
C="--train-samples 50000 --val-samples 5000 --batch-size 128 --policy-target-weight 0.0"
stage s1 --epochs 150 ${C} --method-name ${NAME}_150ep || exit 1
stage s2 --resume "${OUT}/s1.pt" --epochs 60 ${C} --lr 1e-4 --method-name ${NAME}_210ep || exit 1
stage s3 --resume "${OUT}/s2.pt" --epochs 60 ${C} --lr 5e-5 --method-name ${NAME}_270ep || exit 1
stage s4 --resume "${OUT}/s3.pt" --epochs 60 ${C} --lr 2.5e-5 --method-name ${NAME}_330ep || exit 1
score_as_agent "${NAME}" "${OUT}/s4_predictions.json" "${OUT}/s1_predictions.json"
