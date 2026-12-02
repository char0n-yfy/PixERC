<h1 align="center">PixERC</h1>

<p align="center">
  <strong>Pixel-Space Endpoint-Response Correction for Black-Box Image Watermark Removal</strong><br>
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
  <a href="#quick-start">Quick Start</a> ·
  <a href="#pretrained-checkpoint">Checkpoint</a> ·
  <a href="#training">Training</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/pixerc-overview.png" width="800" alt="Three schematic regeneration paths. PixERC estimates a correction field from probe endpoints and applies it during regeneration.">
</p>

This repository contains the training and single-image inference code for PixERC, a method for studying the robustness of invisible image watermarks. PixERC trains a pixel-space MeanFlow prior on clean ImageNet images. At inference, the frozen prior uses DINOv2 features and Sobel edges from one input image. PixERC estimates an image-specific correction field from high-noise probe endpoints and applies it during regeneration. The default regeneration rollout takes one step after the probe passes.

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
