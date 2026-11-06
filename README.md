# Emulating Human-like Adaptive Vision for Efficient and Flexible Machine Visual Perception

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.15333"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.15333-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.15333](https://arxiv.org/abs/2509.15333) |
|:---|:---|
| **Domain** | Computer Vision / Efficient Active Perception |
| **TL;DR** | AdaptiveNN actively selects a small sequence of task-relevant visual fixations, reducing visual computation while preserving accuracy. |

## Summary

The paper argues that passive full-image processing creates an efficiency bottleneck for modern high-resolution vision. AdaptiveNN addresses this with a coarse-to-fine sequential perception loop: glance, choose a fixation, update state, and stop when enough evidence has been gathered. The reproduction focuses on the paper's visual-search benchmark, where requested digit classes must be localized in cluttered MNIST scenes.

## Problem

Can a vision system solve demanding visual search tasks in cluttered scenes while using only a small fraction of the full image pixels at inference time?

## The paper's method

AdaptiveNN reformulates visual perception as active, coarse-to-fine sequential decision-making. Instead of processing a whole high-resolution image at once, the model begins with a coarse glance, chooses local visual fixations, updates an internal representation, and decides when further observation is no longer worth the cost.

## Key results of the paper

- Visual search success is reported near 87-95% for AdaptiveNN across target counts, versus about 19-20% for DRAM.
- On image classification and real driving scenes, the paper reports large reductions in FLOPs without sacrificing accuracy.
- The model's fixation behavior provides an interpretable record of which regions supported each decision.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-terra-xhigh` | +99.5 |
| `gpt-5.6-luna-xhigh` | +69.8 |
| `gpt-5.6-sol-xhigh` | +30.3 |
| `gpt-5.5-xhigh` | -199.2 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2509.15333 --mode innovate --agent claude-code
sw evaluate 2509.15333
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

