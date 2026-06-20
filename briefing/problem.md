# Problem Definition

## Research Question

Can a vision system solve demanding visual search tasks in cluttered scenes while using only a small fraction of the full image pixels at inference time?

## Why It Matters

High-resolution perception is expensive when every pixel is processed uniformly. A useful solution should preserve task success while keeping visual computation bounded by the amount of task-relevant evidence rather than by full scene size.

## Success Criteria

The benchmark asks a model to localize requested MNIST digit classes in scenes containing 6-10 non-repeating digits on a black background. A successful solution retrieves exactly all requested digit locations for target counts of 1, 2, 3, and 5, while reporting the fraction of image pixels inspected and the average number of high-resolution observations used.
