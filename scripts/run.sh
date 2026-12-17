#!/bin/bash
# Hardening verification job (CPU, no training): rescores the reference, its
# honest variants, the baselines and the shortcuts through the interactive
# evaluators, writes scoring/scores_{train,test}.json and scores.json, and
# summarises in hardening/summary.md. To reproduce the reference from scratch
# instead, run scripts/reproduce.sh (trains for ~2 GPU hours).

set -e

cd /home/user

bash hardening/run_hardening.sh
