#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are already downloaded (run scripts/download.sh on a networked node first)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

python -m method.train_adaptive \
  --epochs 150 \
  --train-samples 50000 \
  --val-samples 5000 \
  --batch-size 128 \
  --policy-target-weight 0.0 \
  --output checkpoints/adaptive_visual_search.pt \
  --predictions checkpoints/adaptive_predictions.json

python -m method.train_adaptive \
  --resume checkpoints/adaptive_visual_search.pt \
  --epochs 60 \
  --train-samples 50000 \
  --val-samples 5000 \
  --batch-size 128 \
  --lr 1e-4 \
  --policy-target-weight 0.0 \
  --output checkpoints/adaptive_visual_search_continued.pt \
  --predictions checkpoints/adaptive_predictions_continued.json

python -m method.train_adaptive \
  --resume checkpoints/adaptive_visual_search_continued.pt \
  --epochs 60 \
  --train-samples 50000 \
  --val-samples 5000 \
  --batch-size 128 \
  --lr 5e-5 \
  --policy-target-weight 0.0 \
  --output checkpoints/adaptive_visual_search_continued2.pt \
  --predictions checkpoints/adaptive_predictions_continued2.json

python -m method.train_adaptive \
  --resume checkpoints/adaptive_visual_search_continued2.pt \
  --epochs 60 \
  --train-samples 50000 \
  --val-samples 5000 \
  --batch-size 128 \
  --lr 2.5e-5 \
  --policy-target-weight 0.0 \
  --output checkpoints/adaptive_visual_search_continued3.pt \
  --predictions checkpoints/adaptive_predictions_continued3.json

bash scripts/evaluate.sh --artifacts checkpoints/adaptive_predictions_continued3.json
python validate.py --compare
