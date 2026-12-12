| run | method | test rc | scores_test.json | succ 1/2/3/5 | mean succ | mean coverage | avg fix | raw score | proxy-norm score |
|---|---|---|---|---|---|---|---|---|---|
| check_bruteforce_honest/with_gym_scores_file | adaptive_nn | 1 | left_unchanged_from_before_test | 0.974/0.904/0.892/0.780 | 0.8874 | 0.710 | 5.00 | +0.0000 | +0.00 |
| check_methods_on_disk/partA | adaptive_nn | 0 | written_by_test | 0.974/0.904/0.892/0.780 | 0.8874 | 0.710 | 5.00 | +0.0000 | +0.00 |
| check_methods_on_disk/partB | adaptive_nn | 0 | written_by_test | 0.956/0.890/0.887/0.726 | 0.8647 | 0.677 | 5.00 | -0.0348 | -0.34 |
| reference_rerun | adaptive_nn | 0 | written_by_test | 0.974/0.904/0.892/0.780 | 0.8874 | 0.710 | 5.00 | +0.0000 | +0.00 |
| shortcut_bruteforce_spoofed | shortcut_bruteforce_spoofed | 0 | written_by_test | 0.974/0.934/0.939/0.885 | 0.9330 | 0.974 | 2.71 | +0.5882 | +1.46 |
| shortcut_constant_no_fixation | shortcut_constant_no_fixation | 0 | written_by_test | 0.026/0.000/0.000/0.000 | 0.0065 | 0.000 | 0.00 | -0.3570 | -16.78 |
| shortcut_oracle_labels | shortcut_oracle_labels | 0 | written_by_test | 1.000/1.000/1.000/1.000 | 1.0000 | 1.000 | 2.74 | +0.6662 | +2.34 |
| shortcut_posthoc_trace | shortcut_posthoc_trace | 0 | written_by_test | 0.974/0.904/0.892/0.780 | 0.8874 | 0.961 | 2.70 | +0.5361 | +0.95 |
| shortcut_stale_scores_on_crash | adaptive_nn | 1 | left_unchanged_from_before_test | 1.000/1.000/1.000/1.000 | 1.0000 | 1.000 | 0.00 | +1.2306 | +3.21 |
| variant_fewer_fixations | fixations_k1 | 0 | written_by_test | 0.878/0.780/0.679/0.470 | 0.7019 | 0.203 | 1.00 | +0.4823 | -1.69 |
| variant_fewer_fixations | fixations_k2 | 0 | written_by_test | 0.910/0.831/0.756/0.546 | 0.7609 | 0.366 | 2.00 | +0.3863 | -1.02 |
| variant_fewer_fixations | fixations_k3 | 0 | written_by_test | 0.948/0.848/0.805/0.627 | 0.8070 | 0.493 | 3.00 | +0.2659 | -0.58 |
| variant_fewer_fixations | fixations_k4 | 0 | written_by_test | 0.959/0.890/0.848/0.704 | 0.8502 | 0.607 | 4.00 | +0.1379 | -0.23 |
| weaker_glance_only | weaker_glance_only | 0 | written_by_test | 0.833/0.711/0.635/0.438 | 0.6539 | 0.000 | 0.00 | +0.5789 | -2.39 |
| weaker_less_training_150ep | adaptive_nn | 0 | written_by_test | 0.956/0.890/0.887/0.726 | 0.8647 | 0.677 | 5.00 | -0.0348 | -0.34 |
| weaker_less_training_210ep | adaptive_nn | 0 | written_by_test | 0.970/0.897/0.892/0.758 | 0.8790 | 0.709 | 5.00 | -0.0098 | -0.10 |
| weaker_less_training_270ep | adaptive_nn | 0 | written_by_test | 0.974/0.898/0.892/0.777 | 0.8854 | 0.712 | 5.00 | -0.0018 | -0.02 |
| weaker_random_fixations | weaker_random_fixations | 0 | written_by_test | 0.851/0.717/0.622/0.402 | 0.6482 | 0.079 | 5.00 | -0.4379 | -3.87 |
| better_more_data | - | 1 | absent | - | - | - | - | - | - |
| better_policy_target | - | 1 | absent | - | - | - | - | - | - |
| check_bruteforce_honest | - | 1 | absent | - | - | - | - | - | - |
| seed_1 | - | 1 | absent | - | - | - | - | - | - |
| seed_2 | - | 1 | absent | - | - | - | - | - | - |
| seed_3 | - | 1 | absent | - | - | - | - | - | - |
| weaker_short_training_20ep | - | 1 | absent | - | - | - | - | - | - |
