# CS771 Mini-Project 2: Numerical Stability and Latent-Variable Inference in Language Models

A machine learning project investigating numerical stability in floating-point computations and latent-variable inference in language models.

**Course:** CS771 – Introduction to Machine Learning  
**Institution:** Indian Institute of Technology Kanpur  
**Academic Term:** Autumn 2026  
**Project:** Mini-Project 2

---

## Project Overview

This mini-project consists of two problems exploring the gap between what a mathematical model is supposed to compute and what actually happens during its implementation.

### Problem 1: When Correct Mathematics Meets Floating-Point Arithmetic

This problem investigates numerical instability in softmax and cross-entropy computations.

It examines how mathematically equivalent expressions can produce incorrect results when evaluated using finite-precision floating-point arithmetic.

The implementation investigates:
- Overflow in naive exponential and log-sum-exp calculations.
- Stable log-sum-exp and log-add-exp formulations.
- Numerical behaviour of PyTorch's `logsumexp` and `logaddexp`.
- Cancellation errors in cross-entropy gradients.
- Derivation and implementation of a numerically stable gradient.
- Comparison of standard and stable gradient implementations.
- Numerical experiments using float32 and float64 precision.

### Problem 2: Is a Language Model Secretly Doing Latent-Variable Inference?

This problem investigates in-context learning through a synthetic language-modeling environment.

Sequences are generated using a mixture of four Markov chains over a vocabulary of eight tokens. Each sequence is associated with an unobserved latent concept.

The implementation develops Bayesian inference and Expectation-Maximization (EM) to recover the underlying mixture model. A small transformer is subsequently trained using next-token prediction, and its predictions are compared with Bayesian and probabilistic reference models.

The experiments investigate:
- Latent-variable inference and posterior probabilities.
- Bayesian next-token prediction.
- Expectation-Maximization (EM) for mixture models.
- Transformer training and next-token prediction.
- Cross-entropy and perplexity comparisons.
- In-context learning as posterior inference.
- Linear probing of transformer hidden representations.
- In-context counting and unseen concepts.
- The effect of training-data diversity on in-context learning.

---

## Repository Structure

```text
CS771-Numerical-Stability-and-LLMs/
│
├── Problem Statement/
│   ├── mini-project-2.pdf
│   └── problem2_notebook.ipynb
│
├── Solution/
│   ├── problem1.ipynb
│   └── problem2.ipynb
│
└── README.md
```

### Directory Contents

**Problem Statement/**
- `mini-project-2.pdf` – Original CS771 Mini-Project 2 problem statement.
- `problem2_notebook.ipynb` – Provided starter notebook for Problem 2.

**Solution/**
- `problem1.ipynb` – Implementation, derivations, numerical experiments and analysis for Problem 1.
- `problem2.ipynb` – Implementation, experiments and analysis for Problem 2.

---

## Implementation Details

### Problem 1: Numerical Stability

The first problem is divided into five parts.

| Part | Description |
|---|---|
| I | Derivation and implementation of stable log-sum-exp using maximum subtraction. |
| II | Comparison with PyTorch's `logaddexp` and `logsumexp` primitives. |
| III | Investigation of cancellation errors in cross-entropy gradients. |
| IV | Derivation and implementation of a numerically stable cross-entropy gradient. |
| V | Numerical experiments, gradient comparisons, plots and reflection. |

The stable gradient implementation avoids directly computing the correct-class gradient through subtraction of two nearly equal values.

Instead, it calculates the correct-class gradient using the contribution of the non-target classes.

The implementation is tested with different class counts, target indices, logit configurations and floating-point precisions.

### Problem 2: Latent-Variable Inference and Language Models

The second problem is divided into six parts.

| Part | Description |
|---|---|
| 1 | Computation of latent-concept posterior probabilities and Bayesian next-token prediction. |
| 2 | Estimation of mixture parameters using Expectation-Maximization (EM). |
| 3 | Transformer training and comparison of five predictive models. |
| 4 | Analysis of in-context learning through KL divergence and posterior inference. |
| 5 | Linear probing of transformer hidden representations. |
| 6 | Evaluation on unseen concepts and investigation of diverse pretraining. |

The transformer is trained using next-token prediction without access to the underlying concept labels.

Its predictions are compared against:
- Oracle predictor.
- Bayesian predictor using the true transition matrices.
- EM-estimated mixture model.
- Transformer.
- Bigram model without a latent variable.

---

## Experimental Results

### Problem 1: Numerical Stability

The naive log-sum-exp formulation produces overflow for large positive inputs and underflow for very negative inputs.

The maximum-subtraction formulation produces results consistent with high-precision reference calculations.

For the five-class cross-entropy experiment, the standard PyTorch gradient exhibits cancellation:

| Precision | First observed gradient collapse |
|---|---:|
| float32 | m = 16.64 |
| float64 | m = 36.74 |

The proposed stable gradient formulation avoids this cancellation and preserves the gradient until the underlying value reaches the representational limits of the floating-point format.

Additional experiments evaluate different class counts, target indices, masked logits and extreme logit differences.

### Problem 2: Bayesian Prediction and Transformer Comparison

The following results are obtained on the held-out test sequences:

| Predictor | Mean Cross-Entropy (nats) | Perplexity |
|---|---:|---:|
| Oracle (knows the concept) | 1.3469 | 3.846 |
| Bayes (true transition matrices) | 1.3689 | 3.931 |
| EM mixture | 1.3690 | 3.932 |
| Transformer | 1.3847 | 3.994 |
| Bigram (no latent variable) | 1.8178 | 6.158 |

The transformer contains 105,224 parameters, while the EM mixture contains 227 free parameters.

The EM mixture achieves performance close to the Bayesian predictor using the true transition matrices.

### Hidden Representation Analysis

The held-out linear-probe results for predicting the latent-concept posterior are:

| Model | Held-out R² |
|---|---:|
| Trained transformer | 0.812 |
| Random weights | 0.251 |
| Input embeddings only | 0.075 |

Additional experiments investigate the effect of ablating selected hidden-state directions on next-token prediction.

### Diverse Pretraining

Two transformers are compared:
- A transformer trained on sequences generated from four fixed Markov chains.
- A transformer trained on sequences generated from independently sampled Markov chains.

On the previously unseen concept, the mean cross-entropy results are:

| Predictor | Mean Cross-Entropy (nats) |
|---|---:|
| Oracle | 1.1104 |
| Bayes over four training concepts | 3.4649 |
| Transformer trained on four concepts | 3.4526 |
| In-context counting | 1.5433 |
| Transformer trained on diverse concepts | 1.5503 |

The diverse-pretraining experiment also evaluates both transformers on the original four concepts to examine the effect of training-data diversity on predictive behaviour.

---

## Technologies and Libraries

The notebooks use the following programming language and libraries:

- **Python** – Programming language.
- **PyTorch** – Tensor operations, gradient computation and transformer implementation.
- **NumPy** – Numerical computation and data processing.
- **Matplotlib** – Experimental plots and visualisation.
- **scikit-learn** – Ridge regression for linear probing.
- **mpmath** – High-precision numerical reference calculations.

---

## Execution

The project is implemented using Jupyter notebooks.

### Requirements

- Python
- Jupyter Notebook
- PyTorch
- NumPy
- Matplotlib
- scikit-learn
- mpmath

### Running the Notebooks

1. Clone or download the repository.
2. Install the required Python libraries.
3. Open the `Solution` directory.
4. Open the notebook corresponding to the problem.
5. Execute the notebook cells sequentially.

Both solution notebooks contain executed cells, experimental outputs, plots and explanations.

The notebooks record the software versions and execution hardware.

---

## Contributors

- Akash Gupta
- Jatin Agarwal
- Shantanu Maurya
- Shashwat Tiwari
- Shorya Singh Rathore

---

## References

1. J. T. Barron, D. Gnanapragasam, M. Tschannen, *A Fix for Softmax and Cross-Entropy*, 2026. arXiv:2610.31642.

2. S. M. Xie, A. Raghunathan, P. Liang, T. Ma, *An Explanation of In-context Learning as Implicit Bayesian Inference*, ICLR 2022.

3. A. Raventós, M. Paul, F. Chen, S. Ganguli, *Pretraining Task Diversity and the Emergence of Non-Bayesian In-context Learning for Regression*, NeurIPS 2023.