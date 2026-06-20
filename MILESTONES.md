# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-20 07:59] - none
- Started from a partial/template workspace for paper 2509.15333.
- Identified AdaptiveNN as a sequential active-vision framework with fixations, recurrent state, task loss, and self-rewarding policy-gradient training.

### [2026-06-20 08:37] - method_runs
- Implemented deterministic MNIST visual-search scene generation.
- Added an AdaptiveNN-style model with coarse glance encoding, local fixation crops, recurrent state updates, fixation policy, value head, and per-step task predictions.

### [2026-06-20 10:07] - core_claim_plus
- Trained the scaled visual-search reproduction for 150 epochs on 50k generated scenes and evaluated on 5k scenes.
- Reproduced the core efficiency claim across 1, 2, 3, and 5 requested digit settings: strong exact localization while observing 0.113 of image pixels.
- Results exceed the paper's RAM/DRAM visual-search baselines on all target-count settings and are close to the reported AdaptiveNN result for 1-3 targets.

### [2026-06-20 10:20] - core_claim_plus
- Audited the implementation for reproduction integrity.
- Disabled the optional supervised fixation-policy stabilizer by default and prepared a fresh run driven by self-rewarding policy-gradient training.

### [2026-06-20 10:45] - core_claim
- Continuation audit reset the trusted milestone to `core_claim` pending a fresh post-fix run.
- Replaced hand-shaped target-hit rewards with differential task-loss rewards matching the paper's self-rewarding RL objective.

### [2026-06-20 11:10] - core_claim_plus
- Completed a fresh 150-epoch post-audit run with the supervised fixation stabilizer disabled and task-loss differential rewards as the policy-learning signal.
- Reproduced the visual-search efficiency claim across 1, 2, 3, and 5 requested digit settings: success rates 0.957, 0.888, 0.866, and 0.742 while observing 0.113 of image pixels with 5 fixations.
- The trusted artifact now beats the paper's RAM/DRAM visual-search baselines on all target-count settings and validates the reusable environment through `python validate.py --compare`.
