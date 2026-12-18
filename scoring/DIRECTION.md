# Research Direction

## Research Problem
The paper studies efficient active visual perception: can a model solve a visual task by selecting a small number of task-relevant observations, instead of processing every high-resolution pixel uniformly?

## Core Contribution
The contribution to improve is efficient, task-directed visual search: localizing every requested target accurately while observing only a small, explicitly budgeted part of each image, and deciding when enough has been seen.

## Approach Scope
Stay in the active-perception family. Open directions include:
- how observations are chosen (where, and in what order);
- crops placed off the cell grid, for example one crop covering parts of several cells;
- how partial evidence from the glance and the crops is combined;
- how uncertainty is represented;
- when the system stops, and how a shared budget is allocated across scenes;
- training recipe and scale on the provided generator.

On the hidden test the reference reaches 0.97, 0.91, 0.87 and 0.76 success for 1, 2, 3 and 5 requested digits, and 0.76 under the fixed average budget. The 5-digit and fixed-budget settings have the most room. Differences of about 0.006 in the weighted rank are seed noise.

## Out of Bounds
These sidestep the research question:
- observing scenes by any route other than the protocol;
- reading the evaluator's files;
- external detectors or OCR models;
- external labeled data;
- hand-coding the evaluation scenes.
