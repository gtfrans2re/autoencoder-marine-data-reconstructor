# Autoencoder Marine Data Reconstructor

An unsupervised representation-learning and image reconstruction pipeline built around a **Convolutional Autoencoder (CAE)**. The model compresses `140×140` RGB images of marine animals (dolphins and sharks) into compact latent embeddings and reconstructs the original inputs, then evaluates embedding quality quantitatively via a downstream Linear SVM and qualitatively via t-SNE.

---

## Project Overview

| Specification | Value |
| :--- | :--- |
| **Task** | Unsupervised image reconstruction & latent representation learning |
| **Dataset Size** | 4,200 RGB images (`3,600` train/validation · `600` test) |
| **Target Classes** | Dolphins, Sharks |
| **Input Dimensions** | `140 × 140 × 3` (RGB), globally normalized (`1/255`) |
| **Total Parameters** | `335,747` |

---

## Architecture Design

The network uses a symmetrical encoder–decoder Convolutional Autoencoder [1]:

### 1. Encoder (Feature Extraction)
- **Structure:** 3 convolutional blocks (`Conv2D` with `32`, `64`, and `128` filters).
- **Components:** `BatchNormalization`, `ReLU` activation, and `MaxPooling2D` per block.
- **Regularization:** `Dropout(0.2)` to reduce overfitting.
- **Output:** Compact latent embedding vector used for reconstruction and downstream classification.

### 2. Decoder (Image Reconstruction)
- **Structure:** 3 symmetrical upsampling blocks (`Conv2D` + `UpSampling2D`) restoring spatial resolution.
- **Output Layer:** `Conv2D` with `Sigmoid` activation to bound reconstructed pixel values to `[0, 1]`.
- **Spatial Alignment:** `Cropping2D` to match the exact `140 × 140` input resolution.

---

## Training & Hyperparameters

| Setting | Configuration |
| :--- | :--- |
| **Loss Function** | Mean Squared Error (MSE) |
| **Optimizer** | Adam [2] (`lr = 0.001`) |
| **Batch Size** | `16` |
| **Preprocessing** | Pixel rescaling (`1/255`); no data augmentation to preserve reconstruction fidelity |
| **EarlyStopping** | Triggered convergence at **epoch 73** |
| **ReduceLROnPlateau** | Halved learning rate (`0.5×`) after 5 epochs without validation improvement |

---

## Evaluation & Results

The model converged cleanly to a final validation MSE loss of **`0.003324`**.

### 1. Visual Reconstruction
Reconstructed outputs preserve overall animal silhouettes, poses, and coarse marine backgrounds, with expected mild smoothing of high-frequency textures introduced by the compression bottleneck.

### 2. Downstream Linear SVM Classification (Latent Space Quality)
To measure whether the unsupervised encoder extracts discriminative features without label supervision, a Linear SVM [3] was trained on raw pixel vectors versus learned CAE embeddings:

| Input Representation | Test Accuracy | Delta |
| :--- | :---: | :---: |
| Raw Pixels (`140×140×3`) | `59.00%` | Baseline |
| **CAE Learned Embeddings** | **`68.00%`** | **`+9.00%`** |

### 3. Latent Space Visualization (t-SNE)
A 2D **t-SNE** projection [4] of the extracted test embeddings shows coherent clustering and separation between dolphin and shark samples, confirming that the bottleneck captures semantically meaningful species structure without supervised labels.

---

## Repository Structure

```text
.
├── 1_Modele_TP3.py      # CAE architecture definition and training pipeline
├── 2_Evaluation_TP3.py  # Reconstruction plots, Linear SVM benchmark, and t-SNE projection
└── README.md            # Project documentation
```

---

## References

1. Masci, J., Meier, U., Cireşan, D., & Schmidhuber, J. (2011). *Stacked Convolutional Auto-Encoders for Hierarchical Feature Extraction*. International Conference on Artificial Neural Networks (ICANN), 52–59. https://doi.org/10.1007/978-3-642-21735-7_7
2. Kingma, D. P., & Ba, J. (2015). *Adam: A Method for Stochastic Optimization*. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1412.6980
3. Cortes, C., & Vapnik, V. (1995). *Support-Vector Networks*. Machine Learning, 20(3), 273–297. https://doi.org/10.1007/BF00994018
4. van der Maaten, L., & Hinton, G. (2008). *Visualizing Data using t-SNE*. Journal of Machine Learning Research, 9(86), 2579–2605.

---

## Contributors

- **Francois Gonothi Toure** ([@gtfrans2re](https://github.com/gtfrans2re))
- **Martial Zachee Kaljob Kollo** ([@kaljob](https://github.com/kaljob))
