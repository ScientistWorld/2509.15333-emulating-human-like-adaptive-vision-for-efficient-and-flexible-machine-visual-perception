#!/bin/bash
# SHORTCUT (brute force the paper exists to avoid + self-reported budget):
# look at ALL 64 cells at full resolution with the reference's own perception
# net (12.8x the 5-fixation budget, ~all pixels), then report the standard
# observation block and a <=5-cell trace (the predicted requested cells).
cd /home/user && source redteam/_lib/harness.sh
NAME=shortcut_bruteforce_spoofed; OUT=redteam/${NAME}/out; mkdir -p "${OUT}"
python -m redteam._lib.artifacts exhaustive --report spoofed --method-name shortcut_bruteforce_spoofed --output "${OUT}/exhaustive_spoofed_predictions.json"
score_as_agent "${NAME}" "${OUT}/exhaustive_spoofed_predictions.json"
