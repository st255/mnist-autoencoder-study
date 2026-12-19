# MNIST Autoencoder Study

> **Disclaimer:** This project was developed as a learning and research exercise to better understand neural network representations and autoencoder architectures. Feel free to use or modify the code.

## Table of Contents

- [Introduction](#introduction)
- [Repository Structure](#repository-structure)
- [Experimental Setup](#experimental-setup)
- [Study Progress](#study-progress)
- [1. Traditional Autoencoder](#1-traditional-autoencoder)
- [2. Sparse Autoencoder (SAE)](#2-sparse-autoencoder-sae)
- [Key Findings](#key-findings)
- [How To Run](#how-to-run)

---

## Introduction

This study explores optimal hyperparameter and architectural configurations for various Autoencoder (AE) models trained on the MNIST dataset. Each architecture is studied in two steps:

1. **Hyperparameter search:** one parameter is changed at a time while the rest are fixed, and the best value is carried over to the next experiment.
2. **Analysis of the best model:** reconstructions, latent space projections and, for the sparse autoencoder, interpretation of the learned features.

---

## Repository Structure

```
mnist-autoencoder-study/
├── README.md
├── pipelines/
│   ├── autoencoder_pipeline.ipynb          # Traditional (compression) autoencoder
│   └── sparse_autoencoder_pipeline.ipynb   # Top-k sparse autoencoder
└── images/
    ├── ae/                                 # Figures of the traditional autoencoder
    └── sae/                                # Figures of the sparse autoencoder
        ├── train_losses/                   # Train / validation curves
        ├── dead_neurons/                   # Neuron usage plots
        ├── umap/                           # Latent space projections
        └── features/                       # Feature interpretation (deltas, steering, rotation)
```

---

## Experimental Setup

### Dataset And Augmentation

To increase difficulty and test model robustness, a random spatial transformation is applied to every image of the dataset (train, validation and test):

```python
transforms.RandomAffine(
    degrees=10,
    translate=(0.04, 0.04),
    scale=(0.96, 1.04),
    interpolation=InterpolationMode.BILINEAR
)
```

The 60,000 images of the MNIST training set are split into **80% train / 10% validation / 10% test**. The official MNIST test set is not used.

### Architecture

Both autoencoders share the same convolutional encoder and a mirrored decoder. Every convolutional and hidden linear layer is followed by `BatchNorm` and the activation function under study. `d` is the latent dimension.

| Block   | Layer                          | Output shape |
|---------|--------------------------------|--------------|
| Encoder | Conv 3×3, stride 1             | 4 × 28 × 28  |
|         | Conv 3×3, stride 2             | 8 × 14 × 14  |
|         | Conv 3×3, stride 2             | 16 × 7 × 7   |
|         | Linear (+ Dropout)             | 4·d          |
|         | Linear (+ latent activation)   | d            |
| Decoder | Linear (+ Dropout)             | 4·d          |
|         | Linear                         | 16 × 7 × 7   |
|         | ConvTranspose 3×3, stride 2    | 8 × 14 × 14  |
|         | ConvTranspose 3×3, stride 2    | 4 × 28 × 28  |
|         | ConvTranspose 3×3 + Sigmoid    | 1 × 28 × 28  |

### Training And Evaluation

- **Optimizer:** Adam, learning rate `1e-3`, batch size `1024`.
- **Pipelines:** the notebooks in `pipelines/` automate training runs and parameter sweeps through a list of configurations.
- **Runs:** each configuration is trained from scratch 10 times and the results are averaged, to ensure statistical reliability.
- **Metrics:** whatever loss a model is trained with, it is evaluated on the test split with three metrics: **MSE**, **L1** and **SSIM** (reported as `1 − SSIM`). **Lower is better in all of them.** The comparison plots of this README show one panel per metric.

L1 and SSIM reflect perceived reconstruction quality better than MSE, which tends to favour blurry reconstructions. They are therefore given more weight when the metrics disagree.

---

## Study Progress

- [x] **Traditional Autoencoder** (Image compression)
- [x] **Sparse Autoencoder** (Feature extraction)
- [ ] **Variational Autoencoder** (Image generation)
- [ ] **Denoising Autoencoder** (Image restoration / modification)

### Roadmap & TODO
- [ ] Implement VGG / Perceptual Loss
- [ ] Clean and unify code repository

---

## 1. Traditional Autoencoder

This section evaluates standard convolutional autoencoder architectures designed primarily for image compression and dimensionality reduction.

Pipeline: [`pipelines/autoencoder_pipeline.ipynb`](pipelines/autoencoder_pipeline.ipynb)

### Activation Functions
Three activation functions were evaluated: ReLU, Leaky ReLU and SiLU. SiLU achieved the best L1 and SSIM scores, while ReLU and Leaky ReLU were slightly better in MSE. SiLU was selected because of its advantage in the two perceptual metrics. Its smooth, non-monotonic curve preserves small negative activations instead of cutting them to zero.

<p align="center">
  <img src="images/ae/activation_functions.png" width="800" alt="Activation Functions Comparison">
</p>

### Latent Activation Functions
The activation applied to the output of the encoder (the latent vector) was also studied: no activation, Sigmoid and Tanh. **Tanh** obtained the lowest error in all three metrics. Sigmoid was the worst option, even worse than leaving the latent vector without activation.

<p align="center">
  <img src="images/ae/latent_activation_functions.png" width="800" alt="Latent Activation Functions Comparison">
</p>

### Dropout Rate
Dropout rates from 0.0 to 0.4 were tested. The error grows steadily with the dropout rate in every metric, so the optimal rate was **0.0**. The `RandomAffine` augmentation already acts as a regularizer, and adding dropout only reduced reconstruction quality.

<p align="center">
  <img src="images/ae/dropout_training.png" width="800" alt="Dropout Training Curves">
</p>

Test metrics for each dropout rate:

<p align="center">
  <img src="images/ae/dropout.png" width="800" alt="Dropout Evaluation">
</p>

### Latent Dimension
A logarithmic scale was tested to find the optimal compression-to-quality ratio: `[2, 4, 8, 16, 32, 64]`. A dimension of **32** yielded the best trade-off: it performed almost identically to 64 while clearly outperforming 16, with a lower parameter count.

### Loss Function
The following reconstruction loss functions were used for training:
- MSE
- L1
- SSIM
- SSIM + L1

Training with MSE gives the best MSE score but much worse L1 and SSIM scores than the rest. The combination of **SSIM + L1** yielded the best overall performance by balancing structural similarity (SSIM) with pixel precision (L1). The optimal configuration used $\alpha = 0.4$:

$$\mathcal{L} = 0.4 \cdot \text{L1} + 0.6 \cdot (1 - \text{SSIM})$$

<p align="center">
  <img src="images/ae/loss_functions.png" width="800" alt="Loss Functions Comparison">
</p>

### Optimal Configuration

```python
{
    "id": "Optimal",
    "act_function": nn.SiLU,
    "latent_act_function": nn.Tanh,
    "dropout_rate": 0.0,
    "latent_dim": 32,
    "loss_function": SSIML1Loss(alpha=0.4),
    "epochs": 19
}
```

- **Original image size:** $28 \times 28 = 784$
- **Latent vector size:** $32$
- **Compression ratio:** $\frac{784}{32} = 24.5$
- **Dimensionality reduction:** $\left(1 - \frac{32}{784}\right) \times 100 \approx 95.92\%$

#### Reconstruction Results
Original images (top) and reconstructions generated by the optimal configuration (bottom):

<p align="center">
  <img src="images/ae/reconstructed.png" width="800" alt="Reconstructed Images">
</p>

#### Latent Space Projection
UMAP projection of the 32-dimensional latent space of the test split, coloured by digit:

<p align="center">
  <img src="images/ae/umap.png" width="600" alt="UMAP Projection">
</p>

---

## 2. Sparse Autoencoder (SAE)

Unlike compression autoencoders, a Sparse Autoencoder (SAE) projects information into a **higher-dimensional** latent space where only a few neurons are active for each sample. The goal is to extract disentangled, interpretable features instead of compressing the image.

Pipeline: [`pipelines/sparse_autoencoder_pipeline.ipynb`](pipelines/sparse_autoencoder_pipeline.ipynb)

### How Sparsity Is Enforced

- **Latent activation:** `nn.ReLU`, so latent activations are never negative.
- **Top-k:** only the $k$ largest activations of each sample are kept and the rest are set to zero before decoding. L1 regularization was also tested, but it shrank all activations uniformly instead of forcing a structured sparsity. Top-k gives exact control over the number of active features.
- **Dead neurons:** top-k can leave neurons that are never selected. These **dead neurons** never receive gradient through the sparse path, so they stop learning. In this study a neuron is considered dead if it is never active over the whole dataset.
- **Auxiliary loss:** to keep every neuron learning, a fraction $t$ of the reconstruction loss of the **dense** latent vector (before top-k) is added to the sparse loss:

```python
loss = criterion(reconstructed_topk, images) + t * criterion(reconstructed_dense, images)
```

### Fixed Parameters
The following settings were carried over from the traditional autoencoder:

```python
{
    "act_function": nn.SiLU,
    "dropout_rate": 0.0,
    "loss_function": SSIML1Loss(alpha=0.4),
    "epochs": 19
}
```

### Top-k And Latent Dimension

The two parameters pull in opposite directions:

- **$k$:** as low as possible, to force sparsity and feature disentanglement. If it is too low, reconstruction quality drops and dead neurons increase.
- **Latent dimension:** high enough to extract fine-grained features. Past a certain size the returns diminish: features become too specific and more of them are needed per sample.

#### Wide Sweep
Latent dimensions $1024$–$4096$ and $k$ values $16$–$64$:

<p align="center">
  <img src="images/sae/train_losses/train_losses_1024-4096.png" width="800" alt="Wide Sweep Training Loss">
  <img src="images/sae/losses_1024-4096.png" width="800" alt="Wide Sweep Test Metrics">
</p>

**Key observations:**
- $k=16$ is by far the worst option for every latent dimension. The augmented MNIST dataset needs at least 32–64 active features for an accurate reconstruction.
- Dimension $4096$ is worse than $1024$ and $2048$ for every $k$, so it was discarded.
- Between $1024$ and $2048$ there is no clear winner: $2048$ is slightly better with $k=64$, and $1024$ with $k=32$. Both were kept for a refined comparison.

#### Refined Sweep
Comparison of $k \in \{32, 64\}$ and dimension $\in \{1024, 2048\}$:

<p align="center">
  <img src="images/sae/train_losses/train_losses_1024-2048.png" width="800" alt="Refined Sweep Training Loss">
  <img src="images/sae/losses_1024-2048.png" width="800" alt="Refined Sweep Test Metrics">
</p>

- `k=64, dim=2048` obtains the lowest error in the three metrics, closely followed by `k=64, dim=1024`.
- `k=32, dim=2048` is clearly the worst. With few active neurons, a wider latent space makes training harder.
- `k=32, dim=1024` has a slightly higher error than the $k=64$ models, while using half the active features.

### Auxiliary Loss Weight ($t$)
Using `k=32, dim=1024`, the weight of the auxiliary dense loss was tested with $t \in \{0.05, 0.10, 0.15, 0.20\}$. Each figure shows how often every neuron is active (left) and the same frequencies sorted from most to least used (right). The flat tail at zero on the right plot corresponds to the dead neurons.

| $t$  | Dead neurons    |
|------|-----------------|
| 0.05 | 168/1024 (16.41%) |
| 0.10 | 67/1024 (6.54%)   |
| 0.15 | 58/1024 (5.66%)   |
| 0.20 | 36/1024 (3.52%)   |

<p align="center">
  <b>t = 0.05</b><br>
  <img src="images/sae/dead_neurons/0.05-dead-neurons.png" width="600" alt="Dead Neurons t=0.05">
</p>

<p align="center">
  <b>t = 0.10</b><br>
  <img src="images/sae/dead_neurons/0.1-dead-neurons.png" width="600" alt="Dead Neurons t=0.10">
</p>

<p align="center">
  <b>t = 0.15</b><br>
  <img src="images/sae/dead_neurons/0.15-dead-neurons.png" width="600" alt="Dead Neurons t=0.15">
</p>

<p align="center">
  <b>t = 0.20</b><br>
  <img src="images/sae/dead_neurons/0.2-dead-neurons.png" width="600" alt="Dead Neurons t=0.20">
</p>

Higher values of $t$ reduce dead neurons, but they also give more weight to the dense reconstruction, which is not the real objective, and the sparse reconstruction gets worse. `t = 0.15` kept the dead neuron rate between 3% and 6% across runs without noticeably hurting reconstruction quality, so it was selected. From $t = 0.20$ on, the drop in reconstruction quality became noticeable.

### Dead Neurons Of The Refined Configurations
With $t = 0.15$, dead neuron rates of the four refined configurations:

| Configuration     | Dead neurons       |
|-------------------|--------------------|
| `k=32, dim=1024`  | 44/1024 (4.30%)    |
| `k=32, dim=2048`  | 142/2048 (6.93%)   |
| `k=64, dim=1024`  | 98/1024 (9.57%)    |
| `k=64, dim=2048`  | 210/2048 (10.25%)  |

<p align="center">
  <img src="images/sae/dead_neurons/dead_neurons_k=32.png" width="410" alt="Dead Neurons k=32">
  <img src="images/sae/dead_neurons/dead_neurons_k=64.png" width="410" alt="Dead Neurons k=64">
</p>

### Choice Of The Optimal Configuration
`k=64, dim=2048` reconstructs best, but `k=32, dim=1024` was chosen because:

- It uses **half the active features** per sample, which is the main goal of a sparse autoencoder.
- It has the **lowest dead neuron rate** (4.30%, versus ~10% for both $k=64$ models).
- Its reconstruction error is only slightly higher, with half the latent size.

### Optimal Configuration

```python
{
    "id": "k=32,dim=1024",
    "act_function": nn.SiLU,
    "latent_act_function": nn.ReLU,
    "dropout_rate": 0.0,
    "latent_dim": 1024,
    "loss_function": SSIML1Loss(alpha=0.4),
    "k": 32,
    "t": 0.15,
    "epochs": 19
}
```

Only $32$ of the $1024$ latent neurons ($\approx 3.1\%$) are active for each image.

#### Reconstruction Results
Original images (top) and reconstructions from the sparse latent vector (bottom):

<p align="center">
  <img src="images/sae/reconstructed.png" width="800" alt="SAE Reconstructed Images">
</p>

#### Latent Space Projections
The sparse latent space of the test split was projected with UMAP using two distance metrics:

- **Cosine distance:** compares the direction of the vectors, ignoring their magnitude. Most digits form compact, well-separated clusters. The main exception is the group of 4, 7 and 9, which share many strokes and overlap.
- **Euclidean distance:** sensitive to which neurons are zero. Vectors that share few active neurons are placed far apart, so clusters are more spread out and split into sub-groups. These sub-groups may correspond to different writing styles of the same digit.

<p align="center">
  <img src="images/sae/umap/umap_cosine.png" width="49%" alt="UMAP Cosine Metric">
  <img src="images/sae/umap/umap_eucl.png" width="49%" alt="UMAP Euclidean Metric">
</p>

### Feature Interpretation

Neuron indices are specific to the trained model shown here: another training run will learn similar features in different positions.

#### Neuron Delta
To see what a single neuron encodes:

1. A null latent vector (`z = 0`) is decoded to obtain a **base image**. Because of the decoder biases, this is not an empty image but a blurry "average digit".
2. Only the selected neuron is activated with a high value (`25`) and the vector is decoded again.
3. The **delta** is the difference between both images. **Red** pixels are ink the neuron **adds**, and **blue** pixels are ink it **removes**.

<p align="center">
  <img src="images/sae/features/four.png" width="49%" alt="Neuron 283 delta: four-like stroke">
  <img src="images/sae/features/two.png" width="49%" alt="Neuron 273 delta: two-like stroke">
  <img src="images/sae/features/zero.png" width="49%" alt="Neuron 296 delta: zero-like ring">
  <img src="images/sae/features/negative.png" width="49%" alt="Neuron 17 delta: negative feature">
</p>

- **Neuron 283:** adds a diagonal stroke and a horizontal bar on the left. The base digit turns into a 4/9 shape.
- **Neuron 273:** adds a diagonal stroke from the top right to the bottom left and a base, which is the characteristic shape of a 2.
- **Neuron 296:** draws an outer ring and empties the centre, producing a 0.
- **Neuron 17:** a **negative** feature. It mostly removes ink, especially from the lower loop and the centre of the digit.

#### Steering
Steering extends the neuron delta to a range of activation values. For neuron 3, increasing its activation progressively moves the strokes of the digit: ink is added on one side of each stroke (red) and removed on the other (blue). The effect grows smoothly with the activation value.

<p align="center">
  <img src="images/sae/features/rotation-feature.png" width="800" alt="Steering of neuron 3">
</p>

#### Rotation Sensitivity
To check whether neuron 3 encodes the orientation of the digit, the sample below was rotated from $-15°$ to $+15°$. The activation of neuron 3 was measured at every angle, before top-k (positive angles are counter-clockwise rotations).

<p align="center">
  <img src="images/sae/features/rotation-image.png" width="300" alt="Sample used for the rotation analysis">
  <img src="images/sae/features/rotation.png" width="600" alt="Activation of neuron 3 vs rotation angle">
</p>

- With a clockwise rotation the activation falls to zero at about $-14°$.
- Between $-2°$ and $+2°$ it stays constant at about $4.7$.
- With a counter-clockwise rotation it rises to its maximum (about $9.3$) at $+6°$, and then decreases.

The neuron responds to the tilt of the digit, which is consistent with the stroke displacement seen in the steering experiment. It should be noted that the augmentation applies rotations of up to $\pm 10°$, so the model has seen tilted digits during training.

---

## Key Findings

- **Traditional autoencoder:** SiLU, a Tanh latent activation, no dropout and the SSIM + L1 loss compress the 784 pixels into 32 values (≈ 96% reduction) with good reconstructions and a latent space where digits are separable.
- **Sparse autoencoder:** with Top-k ($k=32$) on a 1024-dimensional latent space, only ~3% of the neurons are active per image. The auxiliary dense loss with $t = 0.15$ keeps the dead neuron rate around 4–6%.
- **Interpretability:** individual SAE neurons encode recognisable parts of digits (strokes, rings), negative features that erase ink, and geometric properties such as the tilt of the digit.

---

## How To Run

The notebooks were developed in Google Colab with a T4 GPU, but they also run locally with a CUDA GPU (or on CPU, much more slowly).

1. Open a notebook from `pipelines/`.
2. Run the first cell to install the dependencies that are not usually pre-installed (`umap-learn`, `pytorch-msssim`).
3. Edit the `configs` list to choose the models to compare and `RUNS` to set the number of runs.
4. Run all cells. MNIST is downloaded automatically to `./data`.
