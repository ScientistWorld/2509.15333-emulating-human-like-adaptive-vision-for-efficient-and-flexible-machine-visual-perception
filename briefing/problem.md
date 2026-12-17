# Problem Definition

## Research Question

Can a vision system solve demanding visual search tasks in cluttered scenes when it may only look at a small, explicitly budgeted part of each image at high resolution, and spend those looks where they matter?

## Why It Matters

High-resolution perception is expensive when every pixel is processed uniformly. A useful solution keeps task success high while the visual input it consumes is bounded by the evidence the task needs, not by the size of the scene. The same budget should go further when it is spent adaptively: easy scenes need few looks, hard ones more.

## The Task

Each scene is a 224x224 black image holding 6-10 distinct MNIST digits, one per cell of an 8x8 grid of 28x28 cells. The task names 1, 2, 3 or 5 digit classes that are present in the scene; the system must return the grid cell of every requested digit.

The system never receives the full scene. Per scene it gets:

- a 42x42 downsampled view of the whole scene (the glance), and the list of requested digit classes;
- up to 5 high-resolution 28x28 crops at positions it chooses, one request at a time, each answered before the next.

That is at most 11.3% of the scene's pixels. A second setting gives an average of only 2 crops per scene, shared across a batch of 500 scenes (still at most 5 for any one scene).

## Success Criteria

A scene is solved only when every requested digit is placed in its correct cell. The benchmark reports the exact-success rate separately for 1, 2, 3 and 5 requested digits under the 5-crop budget, and for mixed requests under the 2-crops-per-scene average budget. Published systems reach about 87-95% exact success at the 5-crop budget; earlier sequential-attention models reach 16-20%.
