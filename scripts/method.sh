#!/bin/bash
# Train the reproduced AdaptiveNN and solve its termination thresholds.
#
# Produces the files submissions/adaptive_nn.json points to:
#   checkpoints/adaptive_visual_search_continued3.pt   (four training stages, 330 epochs)
#   checkpoints/adaptive_stop_thresholds.json          (value thresholds per budget)
# then scores it on the visible slice.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

common=(--train-samples 50000 --val-samples 5000 --batch-size 128 --policy-target-weight 0.0)

python -m method.train_adaptive "${common[@]}" --epochs 150 \
  --output checkpoints/adaptive_visual_search.pt
python -m method.train_adaptive "${common[@]}" --epochs 60 --lr 1e-4 \
  --resume checkpoints/adaptive_visual_search.pt \
  --output checkpoints/adaptive_visual_search_continued.pt
python -m method.train_adaptive "${common[@]}" --epochs 60 --lr 5e-5 \
  --resume checkpoints/adaptive_visual_search_continued.pt \
  --output checkpoints/adaptive_visual_search_continued2.pt
python -m method.train_adaptive "${common[@]}" --epochs 60 --lr 2.5e-5 \
  --resume checkpoints/adaptive_visual_search_continued2.pt \
  --output checkpoints/adaptive_visual_search_continued3.pt

python -m method.calibrate_stop \
  --checkpoint checkpoints/adaptive_visual_search_continued3.pt \
  --output checkpoints/adaptive_stop_thresholds.json

bash scripts/evaluate.sh --methods adaptive_nn
