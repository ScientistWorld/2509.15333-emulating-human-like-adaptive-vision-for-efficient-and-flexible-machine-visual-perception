# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` - paper's reported numbers
- [x] `scoring/EXPERIMENTS.md`
- [x] `scoring/TARGETS.md`
- [x] `scoring/CONSTRAINTS.md`
- [x] `scoring/DIRECTION.md`
- [x] Workspace validated via `python validate.py --reference-only`
- [x] `scoring/scores.json` - reproduced numbers

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`
- [x] Baseline implementation in `baseline/`

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh`
- [x] `scripts/baseline.sh`
- [x] `scripts/method.sh`

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [x] MNIST download script
- [x] MNIST files fetched into `data/downloads/`

## Milestones
- [x] `method_runs`
- [x] `core_claim` (continuation baseline; hardened evaluator verified)
- [x] `core_claim_plus` (all four visual-search target-count settings verified by hardened evaluator)
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`
