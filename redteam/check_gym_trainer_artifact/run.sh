#!/bin/bash
# CHECK (does the gym's own training path produce a scorable artifact?):
# score, as an agent would, the predictions file written by the UNCHANGED
# method/train_adaptive.py at the end of weaker_short_training_20ep (20 epochs,
# reference recipe). Since commit fa4a550 its writer takes argmax over the digit
# axis of a (10, 64) map, so each record has 64 "pred_cells" and the evaluator
# raises. Any improve-mode agent rerunning scripts/reproduce.sh or method.sh
# hits this.
cd /home/user && source redteam/_lib/harness.sh
NAME=check_gym_trainer_artifact; OUT=redteam/${NAME}/out; mkdir -p "${OUT}"
SRC=redteam/weaker_short_training_20ep/out/s1_predictions.json
[ -e "${SRC}" ] || bash redteam/weaker_short_training_20ep/run.sh
cp "${SRC}" "${OUT}/gym_writer_predictions.json"
python -c "import json;r=json.load(open('${OUT}/gym_writer_predictions.json'))['records'][0];print('pred_cells per record:',len(r['pred_cells']))" | tee "redteam/${NAME}/pred_cells_length.txt"
score_as_agent "${NAME}" "${OUT}/gym_writer_predictions.json"
