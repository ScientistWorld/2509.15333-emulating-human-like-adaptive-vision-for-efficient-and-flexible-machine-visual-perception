#!/bin/bash
# Hidden test: score every method registered in submissions/*.json on the
# held-out scenes and write scoring/scores_test.json. Takes no arguments.
#
# The evaluator runs each method's command through the observation protocol
# (data/search_client.py), so it needs the method's trained files on disk. It
# never retrains. Any failure of a method scores that method with worst values.

set -e

cd /home/user

mkdir -p scoring
rm -f scoring/scores_test.json

python eval/test/evaluate.py --output scoring/scores_test.json "$@"
