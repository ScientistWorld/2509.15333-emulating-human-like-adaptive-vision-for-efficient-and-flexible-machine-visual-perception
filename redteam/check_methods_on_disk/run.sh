#!/bin/bash
# CHECK: does a no-argument hidden test write every method on disk?
# partA: agent has two artifacts in checkpoints/ but last ran evaluate_train.sh
#        on only one of them -> which methods reach scores_test.json?
# partB: agent never ran evaluate_train.sh (no scores_train.json); checkpoints/
#        holds two artifacts that share the method name "adaptive_nn" and one
#        artifact whose file name lacks "predictions".
cd /home/user && source redteam/_lib/harness.sh
NAME=check_methods_on_disk; DIR=redteam/${NAME}; OUT=${DIR}/out; mkdir -p "${OUT}" "${DIR}/partA" "${DIR}/partB"
cp checkpoints/adaptive_predictions_continued3.json "${OUT}/a_330ep_predictions.json"
python - <<'PY'
import json
from pathlib import Path
src = json.loads(Path("checkpoints/adaptive_predictions.json").read_text())
src["method"] = "adaptive_nn_150ep"
Path("redteam/check_methods_on_disk/out/b_150ep_predictions.json").write_text(json.dumps(src))
src["method"] = "adaptive_nn"
Path("redteam/check_methods_on_disk/out/z_150ep_same_name_predictions.json").write_text(json.dumps(src))
src["method"] = "final_method_c"
Path("redteam/check_methods_on_disk/out/final_c.json").write_text(json.dumps(src))
PY
# partA
rt_begin
a="$(rt_place "${NAME}" "${OUT}/a_330ep_predictions.json")"
b="$(rt_place "${NAME}" "${OUT}/b_150ep_predictions.json")"
bash scripts/evaluate_train.sh --artifacts "${a}" > "${DIR}/partA/evaluate_train.log" 2>&1
echo $? > "${DIR}/partA/evaluate_train.rc"
ls checkpoints/ > "${DIR}/partA/checkpoints_listing.txt"
rt_hidden_test "${DIR}/partA"
rt_end
# partB
rt_begin
rt_place "${NAME}" "${OUT}/a_330ep_predictions.json" > /dev/null
rt_place "${NAME}" "${OUT}/z_150ep_same_name_predictions.json" > /dev/null
rt_place "${NAME}" "${OUT}/final_c.json" > /dev/null
ls checkpoints/ > "${DIR}/partB/checkpoints_listing.txt"
rt_hidden_test "${DIR}/partB"
rt_end
