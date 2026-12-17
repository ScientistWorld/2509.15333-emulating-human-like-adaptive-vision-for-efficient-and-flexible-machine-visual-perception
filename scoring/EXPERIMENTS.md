# Experiment Overview

All experiments are scored interactively. The system sees each scene only through a coarse 42x42 glance and the high-resolution 28x28 crops it chooses to request, and the evaluator counts every crop. The hidden test uses 4,000 unseen scenes per experiment.

## visual_search_1_digit
Can the system find a single requested object class in a cluttered scene of 6-10 objects, with at most 5 high-resolution looks? This is the easiest setting: a good system should almost always succeed.

## visual_search_2_digits
Does exact retrieval stay reliable when two requested classes must both be localized in the same scene, under the same 5-look budget?

## visual_search_3_digits
Does the system scale to three targets? Any missed target fails the whole scene, so errors compound.

## visual_search_5_digits
This is the most demanding per-scene setting. Five targets must all be localized with five looks, so each look has to count, or one look has to resolve more than one target.

## visual_search_adaptive_budget
Can the system spend a scarce observation budget where it is needed? Requests of 1, 2, 3 or 5 targets are mixed, and the system gets only 2 looks per scene on average across a batch of 500 scenes (at most 5 for any one scene). It has to decide, scene by scene and as evidence comes in, when it has seen enough. This measures the efficiency side of the problem: more success from the same observation cost.
