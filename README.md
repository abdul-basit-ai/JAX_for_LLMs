<div align="center">

# JAX for Machine Learning and CLIP

**A hands-on JAX notebook collection by Abdul Basit.** Start with regression and classification, then trace how a CLIP-style model would compare an image with its caption.

</div>

> **Problem.** How do you go from fitting a model with JAX arrays and gradients to building a system that compares images and text?
>
> **Approach.** Build training loops for small, inspectable problems first. Then use Flax NNX to draft two Transformer encoders that project image and text features into a shared space.
>
> **Evidence.** The fundamentals notebook contains saved regression fits, loss traces, and an Iris decision-boundary plot. The CLIP notebook defines the model components and the intended scoring path. A full forward pass and contrastive training are open work.

## Start with the notebooks

| Notebook | What to look for |
| --- | --- |
| [Basic ML with JAX](Basic%20ML%20with%20JAX_Starting.ipynb) | Explicit random keys, gradient descent and Adam, L2 regularization, a RANSAC fit, and a softmax classifier trained with `grad` and `jit`. |
| [Draft CLIP model](model_CLIP_Jax_from_Scratch.ipynb) | Attention, MLP blocks, patch embeddings, token embeddings, and a proposed similarity head in Flax NNX. |

## What the regression run showed

The notebook generates 50 noisy samples from **y = 2x + 3**, then adds 20 outliers. The saved results show how a squared-error fit shifts when it sees those points. Fitting again on RANSAC's selected inliers brings the estimates close to the data-generating line in this example.

| Fit | Slope | Intercept |
| --- | ---: | ---: |
| Adam on original samples | 2.0525 | 2.9016 |
| Adam after adding outliers | 4.1459 | 10.0065 |
| RANSAC followed by least squares | 2.0525 | 2.9016 |

The notebook includes the fitted-line plots and the RANSAC inlier/outlier plot. The Iris exercise then uses all 150 examples to fit a multiclass classifier and draws a two-feature decision boundary. Its saved losses are training losses. [Inspect the plots and outputs](Basic%20ML%20with%20JAX_Starting.ipynb)

## How the CLIP draft is organized

The diagram shows the intended forward path. The configuration describes a **224 × 224 image with 32 × 32 patches**, a **77-token text context**, and a **512-dimensional projection space**. [Inspect the model definitions](model_CLIP_Jax_from_Scratch.ipynb)

```mermaid
flowchart LR
    I["Image"] --> P["Patch embeddings + class token"]
    P --> V["Vision Transformer"]
    V --> IV["Project pooled class token"]
    T["Text token IDs"] --> E["Token + position embeddings"]
    E --> X["Text Transformer"]
    X --> TV["Project pooled final token"]
    IV --> S["Scaled image–text similarity matrix"]
    TV --> S
    classDef vision fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef language fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef output fill:#dcfce7,stroke:#16a34a,color:#14532d
    class I,P,V,IV vision
    class T,E,X,TV language
    class S output
```

The current model needs constructor and forward-pass fixes. For example, `CLIP_Model` expects dictionary keys that differ from the supplied `CLIPConfig` dataclass, and the MLP constructor is misspelled. The notebook ends with model definitions. A paired dataset, contrastive loss, training loop, and checkpoint evaluation would be needed to measure image–text retrieval.

## Run the fundamentals notebook

Create a fresh Python environment with JAX, Matplotlib, scikit-learn, and JupyterLab.

```bash
python -m pip install jax matplotlib scikit-learn jupyterlab
python -m jupyterlab "Basic ML with JAX_Starting.ipynb"
```

Run the cells in order. The regression data is generated in the notebook and Iris ships with scikit-learn. The CLIP notebook imports Flax NNX and Optax for its draft components. [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) · [Flax NNX guide](https://flax.readthedocs.io/en/latest/nnx_basics.html)

The CLIP architecture builds on Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (ICML 2021). [Original paper](https://proceedings.mlr.press/v139/radford21a.html)
