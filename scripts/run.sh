#!/bin/bash
# Export value-stopped AdaptiveNN artifacts from the best checkpoint and score them.

set -e

cd /home/user

ckpt="checkpoints/adaptive_visual_search_continued3.pt"

python -m method.train_adaptive \
  --eval-only \
  --resume "${ckpt}" \
  --val-samples 5000 \
  --predictions checkpoints/adaptive_predictions_continued3_fixed.json \
  --method-name adaptive_nn_fixed5

python -m method.train_adaptive \
  --eval-only \
  --resume "${ckpt}" \
  --val-samples 5000 \
  --adaptive-stop \
  --stop-threshold -1.0 \
  --min-fixations 1 \
  --predictions checkpoints/adaptive_predictions_value_stop_m1.json \
  --method-name adaptive_nn_value_stop_m1

python -m method.train_adaptive \
  --eval-only \
  --resume "${ckpt}" \
  --val-samples 5000 \
  --adaptive-stop \
  --stop-threshold -0.5 \
  --min-fixations 1 \
  --predictions checkpoints/adaptive_predictions_value_stop_m05.json \
  --method-name adaptive_nn_value_stop_m05

python -m method.train_adaptive \
  --eval-only \
  --resume "${ckpt}" \
  --val-samples 5000 \
  --adaptive-stop \
  --stop-threshold 0.0 \
  --min-fixations 1 \
  --predictions checkpoints/adaptive_predictions_value_stop_0.json \
  --method-name adaptive_nn_value_stop_0

artifacts=(
  checkpoints/adaptive_predictions_continued3_fixed.json
  checkpoints/adaptive_predictions_value_stop_m1.json
  checkpoints/adaptive_predictions_value_stop_m05.json
  checkpoints/adaptive_predictions_value_stop_0.json
)

bash scripts/evaluate.sh --artifacts "${artifacts[@]}"
bash scripts/evaluate_train.sh --artifacts "${artifacts[@]}"
bash scripts/evaluate_test.sh --artifacts "${artifacts[@]}"
python validate.py --compare
