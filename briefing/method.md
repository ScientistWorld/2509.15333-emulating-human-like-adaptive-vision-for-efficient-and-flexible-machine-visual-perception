# Paper's Method

## Key Contribution

AdaptiveNN reformulates visual perception as active, coarse-to-fine sequential decision-making. Instead of processing a whole high-resolution image at once, the model begins with a coarse glance, chooses local visual fixations, updates an internal representation, and decides when further observation is no longer worth the cost.

## Approach

The method combines a perception network for local crops, a recurrent internal visual state, a policy network that selects the next fixation, a value network that estimates the gain from more observation, and a task head used after each step. Training decomposes into representation learning over outputs at different fixation lengths and self-rewarding reinforcement learning for the non-differentiable fixation choices. The paper augments the representation objective with a downsampled-image regularizer and self-distillation from the final step to earlier steps.

## Main Claims

The central claim is that active visual perception can preserve task performance while substantially reducing inference cost. Secondary claims include online cost adjustability through value thresholds, improved interpretability from fixation patterns, and flexibility across tasks including visual search, classification, medical images, and embodied multimodal control.
