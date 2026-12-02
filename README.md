<p align="center">
  <strong>PixERC: Pixel-Space Endpoint-Response Correction for Black-Box Image Watermark Removal</strong><br>
  Accepted at AAAI 2027
</p>

<p align="center">
  Yanchun Peng<sup>1</sup>, Chongjun Xia<sup>2</sup>, Hai Xue<sup>1</sup>, Na Wang<sup>1</sup>, Heng Yao<sup>1</sup>, Chuan Qin<sup>1,†</sup><br>
  <sup>1</sup> University of Shanghai for Science and Technology &nbsp;·&nbsp; <sup>2</sup> University of Technology Sydney<br>
  <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="https://github.com/char0n-yfy/PixERC">GitHub</a> ·
  <a href="https://huggingface.co/Charonyfy/PixERC">Hugging Face</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#pretrained-checkpoint">Checkpoint</a> ·
  <a href="#training">Training</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/pixerc-overview.png" width="800" alt="Three schematic regeneration paths. PixERC estimates a correction field from probe endpoints and applies it during regeneration.">
</p>

This repository contains the training and single-image inference code for PixERC, a method for studying the robustness of invisible image watermarks. PixERC trains a pixel-space MeanFlow prior on clean ImageNet images. At inference, the frozen prior uses DINOv2 features and Sobel edges from one input image. PixERC estimates an image-specific correction field from high-noise probe endpoints and applies it during regeneration. The default regeneration rollout takes one step after the probe passes.

## Results

[![Qualitative comparison of Tree-Ring on an SD-Prompt image and RivaGAN on an ImageNet image. Each row shows the clean reference, watermarked input, and six removal outputs with enlarged crops.](assets/qualitative-results.png)](assets/qualitative-results.png)

*Figure 3. Qualitative comparison on Tree-Ring with SD-Prompt and RivaGAN with ImageNet.* Enlarged crops show local reconstruction detail. Select the image to view it at full resolution.

Across eight watermarking schemes, PixERC lowers the average detection rate from **0.247** with CtrlRegen to **0.113**, and LPIPS from **0.211** to **0.159**. Lower values indicate fewer detectable watermarks and less perceptual change, respectively.

### Watermark-removal effectiveness

**Table 1.** Avg. Detect is the mean across eight schemes. Detect is the fraction of images still flagged by the watermark detector at a fixed threshold. Lower is better for all metrics in this table.

| Attack | No Attack | Blur | Crop | JPEG | Noise | Resize | VAE | Diffusion | CtrlRegen | NFPA | UnMarker | **PixERC** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Avg. Detect ↓ | 0.998 | 0.990 | 0.977 | 0.967 | 0.997 | 0.998 | 0.490 | 0.618 | 0.247 | 0.413 | 0.477 | **0.113** |

<details>
<summary>Table 1 per-scheme scores</summary>

**In-generation watermarks**

| Attack | StableSignature<br>Acc / Det | Tree-Ring<br>InvDist / Det | SFWMark<br>InvDist / Det | ROBIN<br>InvDist / Det |
| --- | ---: | ---: | ---: | ---: |
| No Attack | 0.994 / 1.000 | 1.000 / 0.996 | 1.000 / 1.000 | 1.000 / 1.000 |
| Blur | 0.980 / 1.000 | 0.969 / 1.000 | 0.995 / 1.000 | 0.961 / 1.000 |
| Crop | 0.990 / 1.000 | 0.637 / 0.970 | 0.213 / 1.000 | 0.296 / 0.970 |
| JPEG | 0.882 / 1.000 | 0.764 / 0.960 | 0.788 / 1.000 | 0.686 / 1.000 |
| Noise | 0.990 / 1.000 | 0.876 / 1.000 | 0.867 / 1.000 | 0.758 / 1.000 |
| Resize | 0.983 / 1.000 | 0.964 / 1.000 | 0.971 / 1.000 | 0.972 / 1.000 |
| VAE | 0.536 / 0.187 | 0.370 / 0.660 | 0.476 / 1.000 | 0.445 / 1.000 |
| Diffusion | **0.474** / 0.019 | 0.238 / 0.400 | 0.383 / 1.000 | 0.273 / 1.000 |
| CtrlRegen | 0.482 / 0.018 | 0.184 / 0.190 | 0.143 / 0.920 | 0.201 / 0.750 |
| NFPA | 0.497 / 0.038 | 0.207 / 0.347 | 0.054 / 0.221 | 0.383 / 1.000 |
| UnMarker | 0.795 / 0.880 | **0.000** / **0.000** | **0.000** / **0.000** | 0.228 / 0.860 |
| **PixERC** | 0.480 / **0.016** | **0.000** / **0.000** | **0.000** / 0.180 | **0.190** / **0.660** |

**Post-processing watermarks**

| Attack | StegaStamp<br>Acc / Det | DwtDctSvd<br>Acc / Det | RivaGAN<br>Acc / Det | HiDDeN<br>Acc / Det |
| --- | ---: | ---: | ---: | ---: |
| No Attack | 1.000 / 1.000 | 0.987 / 0.988 | 0.993 / 0.997 | 0.977 / 1.000 |
| Blur | 1.000 / 1.000 | 0.985 / 0.985 | 0.992 / 0.996 | 0.828 / 0.942 |
| Crop | 0.884 / 1.000 | 0.884 / 0.944 | 0.990 / 0.996 | 0.806 / 0.937 |
| JPEG | 1.000 / 1.000 | 0.977 / 0.976 | 0.957 / 0.988 | 0.753 / 0.810 |
| Noise | 0.999 / 1.000 | 0.985 / 0.985 | 0.991 / 0.997 | 0.962 / 0.997 |
| Resize | 1.000 / 1.000 | 0.986 / 0.986 | 0.993 / 0.997 | 0.975 / 1.000 |
| VAE | 0.866 / 0.973 | 0.521 / 0.029 | 0.520 / 0.021 | 0.535 / 0.054 |
| Diffusion | 0.778 / 0.996 | 0.576 / 0.145 | 0.686 / 0.461 | 0.804 / 0.919 |
| CtrlRegen | 0.533 / 0.033 | 0.510 / 0.014 | 0.521 / 0.022 | 0.523 / 0.032 |
| NFPA | 0.498 / 0.013 | 0.501 / 0.015 | 0.801 / 0.776 | 0.800 / 0.896 |
| UnMarker | 0.496 / **0.010** | 0.616 / 0.150 | 0.965 / 1.000 | 0.784 / 0.920 |
| **PixERC** | **0.119** / **0.010** | **0.498** / **0.008** | **0.516** / **0.016** | **0.452** / **0.015** |

Acc is bit-recovery accuracy. InvDist is normalized residual watermark strength for distance-based detectors. Det is Detect. Bold marks the best reported scores, including ties.

</details>

### Visual and semantic fidelity

**Table 2.** Mean scores from the same eight-scheme benchmark, averaged across the schemes applicable to each metric. Bold marks the best score per metric.

| Metric | VAE | Diffusion | CtrlRegen | NFPA | UnMarker | PixERC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LPIPS ↓ | 0.213 | 0.187 | 0.211 | 0.490 | 0.275 | **0.159** |
| FID ↓ | 69.21 | 60.13 | **55.21** | 65.94 | 181.77 | 59.09 |
| CLIP-T ↑ | 0.266 | 0.264 | 0.259 | 0.254 | **0.271** | 0.267 |
| CLIP-I ↑ | 0.808 | 0.864 | 0.908 | 0.754 | **0.938** | 0.929 |

<details>
<summary>Figure 4 · Removal–fidelity trade-offs</summary>

[![Removal–fidelity curves for in-generation and post-processing watermarks. The six panels plot detection rate against LPIPS, CLIP similarity, or FID.](assets/removal-fidelity-tradeoffs.png)](assets/removal-fidelity-tradeoffs.png)

*Figure 4.* Detection rate versus visual and semantic fidelity for the two watermark families. Select the image to view it at full resolution.

</details>

## Quick Start

### Install

Use Python 3.10–3.12. For GPU inference, install the PyTorch build compatible with your CUDA environment.

```bash
git clone https://github.com/char0n-yfy/PixERC.git
cd PixERC
python -m pip install -e .
```

### Pretrained checkpoint

| Checkpoint | Resolution | Training step | Size | Download |
| --- | --- | ---: | ---: | --- |
| PixERC Sem+Edge, epoch 7 | 512 × 512 | 280,252 | 5.83 GB | [Hugging Face](https://huggingface.co/Charonyfy/PixERC/resolve/weights-v1/weights/pixerc-sem-edge-epoch7.pt?download=true) |

Save the checkpoint as `weights/pixerc-sem-edge-epoch7.pt`. The download uses the `weights-v1` release tag. The [checkpoint manifest](weights/manifest.json) records the SHA-256 and expected file size.

<details>
<summary>Download with the Hugging Face CLI</summary>

With [uv](https://docs.astral.sh/uv/) installed, run these commands from the repository root.

```bash
uvx --from huggingface-hub hf download Charonyfy/PixERC weights/pixerc-sem-edge-epoch7.pt \
  --revision weights-v1 \
  --local-dir .
```

</details>

### Run inference

Replace `input.png` with your input image path.

```bash
pixerc-infer \
  --config configs/sem_edge.yaml \
  --checkpoint weights/pixerc-sem-edge-epoch7.pt \
  --input input.png \
  --output output/result.png
```

The CLI center-crops and resizes the input to 512 × 512. It selects CUDA, MPS, or CPU in that order. It loads [DINOv2-Base](https://huggingface.co/facebook/dinov2-base) on first use. For offline inference, pass `--dino /path/to/dinov2-base` with a local snapshot.

The example uses `--start-time 0.7 --steps 1 --strength 1.0 --seed 42`. The paper uses experiment-specific rollout settings and derives seeds from per-image dataset identifiers.

## Training

The supplied [Sem+Edge configuration](configs/sem_edge.yaml) trains for seven epochs with a global batch size of 32. The paper used two NVIDIA RTX PRO 6000 GPUs with 96 GB of memory each. Prepare the ImageNet training split as `data/imagenet/train/<class>/<image>`, or point `dataset.root` to your ImageNet directory.

```bash
python -m pip install -e '.[train]'
torchrun --standalone --nproc-per-node=2 -m pixerc.main \
  --config configs/sem_edge.yaml \
  --workdir runs/sem-edge
```

Training uses JVP Flash Attention by default. Set `training.jvp_attention_backend: native` in the configuration to use PyTorch math SDPA for the exact JVP. This option can require more GPU memory.

For offline training, point `semantic.dino_model_name` and `loss.convnext_model_name` to local model snapshots and cache the VGG backbone used by LPIPS.

Each run saves the effective configuration, TensorBoard logs, resumable checkpoints, and a model-only checkpoint at `best_checkpoints/checkpoint_best_train_loss_rank1.pt` within its run directory. To resume, set `resume.enabled: true` and point `resume.checkpoint` to a full training checkpoint.

## Citation

```bibtex
@inproceedings{peng2027pixerc,
  title     = {{PixERC}: Pixel-Space Endpoint-Response Correction for Black-Box Image Watermark Removal},
  author    = {Peng, Yanchun and Xia, Chongjun and Xue, Hai and Wang, Na and Yao, Heng and Qin, Chuan},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments and License

PixERC uses [DINOv2](https://huggingface.co/facebook/dinov2-base) for semantic conditioning, [ConvNeXt V2](https://huggingface.co/facebook/convnextv2-base-22k-224) and [LPIPS](https://github.com/richzhang/PerceptualSimilarity) for training losses, and [JVP Flash Attention](https://github.com/amorehead/jvp_flash_attention) for CUDA training.

The training and inference code and the Sem+Edge checkpoint are available
under the [PixERC Non-Commercial Research and Evaluation License](LICENSE).
Commercial use and redistribution require separate written permission.
