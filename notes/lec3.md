# Lecture 3: Architecture

## Overview: Transformer Variants

![variants](../pictures/variants.png)

## Norm

### Pre-norm is usual

[On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)

1. Pre-norm is more stable, could remove warm-up.
2. Pre-norm makes gradient more stable (constant)


**'Double norm'**: Grok, Gemma 2, Olmo 2

### RMSNorm

[Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)

[Data Movement Is All You Need: A Case Study on Optimizing Transformers](https://arxiv.org/abs/2007.00072)

[Why Modern Transformers Use RMSNorm Instead of LayerNorm](https://medium.com/@ashutoshs81127/why-modern-transformers-use-rmsnorm-instead-of-layernorm-5f386be7156c)

[Do Transformer Modifications Transfer Across Implementations and Applications?](https://arxiv.org/abs/2102.11972)

Normalization incurs memory movement (not just flops), see more in GPU lecture.

![norm](../pictures/norm.png)

Dropping bias help optimization stability.

## Activations

ReLU, GeLU, Swish, ELU, GLU, GeGLU, ReGLU, SeLU, SwiGLU, LiGLU

[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)

![glu](../pictures/glu.png)

GLU variants scale down by 2/3


## Hyperparameters

### d_ff / d_model

[Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)

$$
d_{ff} / d_{model} = 4
$$

![dff](../pictures/dff.png)

### num_head * head_dim / model_dim

mostly 1

[Low-Rank Bottleneck in Multi-head Attention Models](https://arxiv.org/abs/2002.07028)

![head_dim](../pictures/head_dim.png)

### Aspect Ratio (d_model / n_layer)

![aspect](../pictures/aspect.png)

### Regularization: Weight Decay

Weight decay interacts with learning rates (cosine schedule)

[Why Do We Need Weight Decay in Modern Deep Learning?](https://arxiv.org/abs/2310.04415)

