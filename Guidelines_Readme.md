# MAE Assignment Guidelines & README

## 1. Architecture Choices

**Objective:** Implement a self-supervised Masked Autoencoder (MAE) system based on an asymmetric encoder-decoder Vision Transformer (ViT) architecture.

### Encoder (ViT-Base)
- **Model:** ViT-B/16
- **Configuration:** Patch Size: 16x16, Image Size: 224x224, 12 layers, 12 heads, ~86M parameters.
- **Why?** The encoder is designed to be highly expressive but computationally cost-effective. MAE's main breakthrough is that the encoder *only operates on the visible, unmasked patches* (just 25% of the image). Skipping the masked patches significantly reduces memory usage and speeds up training. It extracts rich, high-level structural features from the sparse input sequence.

### Architecture Specification Comparison

| Feature | Encoder (ViT-Base) | Decoder (ViT-Small) |
| :--- | :--- | :--- |
| **Model variant** | ViT-B/16 | Custom Lightweight ViT |
| **Patch Size** | 16 x 16 | 16 x 16 |
| **Hidden Dimension** | 768 | 512 (base) / 384 (variant) |
| **Depth (Layers)** | 12 | 8 |
| **Attention Heads** | 12 | 16 |
| **Number of Patches** | 196 (Visible Only: 49) | 196 (Full + Mask Tokens) |
| **Parameters**| ~86M | ~20M |

---

## 2. Techniques & Best Practices

To train the MAE efficiently on limited dual-GPU environments (like Kaggle T4x2), we employed the following methods:

- **Mixed Precision Training (AMP):** Utilizes `torch.cuda.amp.autocast()`, mixing FP16 (Half Precision) and FP32 (Single Precision). This drastically cuts down GPU VRAM usage and speeds up tensor operations while maintaining stability.
- **Cosine Learning Rate Scheduling:** Prevents getting stuck in local minima by smoothly decaying the learning rate rather than using sharp step drops. This enables consistent and faster convergence.
- **Gradient Clipping:** Used `torch.nn.utils.clip_grad_norm_` to cap exploding gradients during early epochs, adding training stability.
- **Proper Weight Decay via AdamW:** AdamW correctly decouples weight decay from gradient updates. Used a custom decay of `0.05` to prevent overfitting.
- **DataParallel:** Wrapped the base model in `nn.DataParallel` to easily leverage both T4 GPUs on Kaggle, effectively splitting batches across devices and speeding up epochs without needing DistributedDataParallel constraints.

---

## 3. Python Functions Used & Functionality

### Core Modeling Functions
- `get_2d_sincos_pos_embed()`: Generates 2-dimensional sinusoidal fixed positional embeddings for spatial awareness without learned parameters.
- `patchify(imgs)`: Reshapes a batch of 2D images `(N, C, H, W)` into a sequence of flattened 1D patches `(N, L, D)` where L is the number of patches and D is pixel dimensionality.
- `unpatchify(x)`: The exact inverse of patchify; restores the sequence of patch tokens back to original spatial image dimensions.
- `random_masking(x, mask_ratio)`: Randomly shuffles patch indices, keeps only the first `(1 - mask_ratio)` fraction of tokens (e.g., 25%), and outputs a binary mask to distinguish visible from discarded subsets.
- `forward_encoder()`: Runs the Heavy ViT encoder exclusively on unmasked patches.
- `forward_decoder()`: Embeds latent representations from the encoder, inserts `mask_token` parameters into skipped positions, and passes them through a light ViT decoder for full image prediction.
- `forward_loss()`: Calculates Mean Squared Error (MSE) loss *strictly* on masked patches, ignoring the already visible patches as instructed by the MAE paper.

### Evaluation & Deployment
- `calculate_metrics()`: Applies scikit-image's `peak_signal_noise_ratio` (PSNR) and `structural_similarity` (SSIM) to quantitatively measure reconstruction quality against ground truth.
- `evaluate_and_visualize()`: Generates qualitative output visualizations (Original vs. Masked Input vs. Reconstruction) directly to the output block and saves figures.
- `infer(image, mask_ratio)`: Gradio inference function that loads uploaded image tensors, passes them through the trained model using customized mask ratios, extracts evaluation metrics, and plots real-time reconstructions for the web UI.

---

## 4. Understanding the Results (Metrics)

Quantitative evaluation is performed using two primary metrics to compare the reconstructed image ($\hat{x}$) against the ground truth original ($x$).

### PSNR (Peak Signal-to-Noise Ratio)
*   **Definition:** Measures the ratio between the maximum possible power of a signal and the power of corrupting noise that affects the fidelity of its representation.
*   **Interpretation:** Higher PSNR indicates better reconstruction quality. In the context of MAE with 75% masking, PSNR values between **20dB and 30dB** are typical and signify a successful semantic "hallucination" of the missing parts.
*   **Formula:** $PSNR = 10 \cdot \log_{10}(\frac{MAX_I^2}{MSE})$

### SSIM (Structural Similarity Index)
*   **Definition:** A perceptual metric that quantifies image quality degradation caused by processing. Unlike MSE, it considers changes in structural information, luminance, and contrast.
*   **Interpretation:** Ranges from -1 to 1, where **1.0** is a perfect match. A score above **0.7** for heavily masked images (75%) suggests the model has successfully captured the global structure and texture of the original scene.

---

## 5. Training Analysis: Epoch vs. Loss

The training pipeline generates a graph showing **MSE Loss** over **Epochs**.

*   **Initial Phase (Rapid Drop):** In the first few epochs, the loss drops significantly as the model learns to identify basic colors and coarse shapes.
*   **Middle Phase (Refinement):** The curve starts to shallow. The model is learning finer details like textures and object boundaries.
*   **Convergence (Plateau):** When the loss stabilizes (plateaus), the model has reached its capacity to reconstruct based on the visible 25% patches.
*   **Significance:** A smoothly descending curve indicates a stable training setup (Learning Rate, Optimizer, and Schedule are well-tuned). Any sharp spikes would suggest instability or gradient explosions.

---

## 6. Viva Preparation Guide

**Q1: What is a Masked Autoencoder (MAE)?**
A self-supervised representation learning method that masks random patches of an input image and attempts to reconstruct them. Doing so trains the model to understand image semantics without explicit labels.

**Q2: Why does the Encoder only process 25% of the input patches?**
To massively reduce the computational footprint and memory usage. It creates a difficult pretext task forcing the model to learn a holistic understanding of objects rather than local edge variations. The Encoder builds the "understanding" while the small Decoder does the "painting."

**Q3: How do positional embeddings help in MAE?**
Transformers are permutation invariant—they have no inherent concept of order. 2D Sine-Cosine Positional embeddings are added to the sequence of patches to inform the model exactly *where* a given patch originated in the 2D spatial grid.

**Q4: Explain the importance of only computing MSE loss on the masked patches?**
Calculating loss only on masked regions forces the network to actually *predict* missing structures from context instead of lazily copying visible patches. It accelerates representation learning for downstream tasks.

**Q5: What is Mixed Precision Training?**
Usually, deep learning relies on 32-bit floats. Mixed Precision dynamically switches safe operations to 16-bit floats. This halves memory usage and allows larger batch sizes or faster processing, critical for large Vision Transformer architectures.

**Q6: How do PSNR and SSIM measure success?**
- **PSNR (Peak Signal-to-Noise Ratio):** Measures the absolute pixel-wise corruption error. Higher is better (less noise).
- **SSIM (Structural Similarity Index):** Measures perceptual structural resemblance (textures, contrast, luminance) and mimics human vision better than MSE. A score of 1.0 means perfect similarity. Masks with high destruction (75%) will inherently have difficulty hitting perfect scores.
