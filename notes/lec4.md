# Lecture 4: Mixture of Experts

## Overview

Same FLOP, more param does better

[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)

MoE training is faster

[OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060)

Performance v.s. Parameters:

![params](../pictures/params.png)

Position of MoE:
+ Typical: MLP -> MoE
+ Less Common: MoE for attention heads

[ModuleFormer: Modularity Emerges from Mixture-of-Experts](https://arxiv.org/abs/2306.04640)
[JetMoE: Reaching Llama2 Performance with 0.1M Dollars](https://arxiv.org/abs/2404.07413)

## Routing

![routing](../pictures/routing.png)

[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)

[DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale](https://arxiv.org/abs/2201.05596)

![moe](../pictures/moe.png)

## Training
Solutions:
+ RL
+ Stochastic perturbation [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)
+ Heuristic 'balancing' losses *(Switch Transformers)*

Stochasticity:
![moe2](../pictures/moe2.png)

Stable Training:
[ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906)

