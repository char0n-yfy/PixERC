# PixERC

Training and single-image inference for **PixERC: Pixel-Space Endpoint-Response Correction for Black-Box Image Watermark Removal**, accepted to AAAI 2027.

PixERC trains an image prior on clean images. Inference uses the frozen prior with semantic features and Sobel edges computed from the input image. Endpoint-response correction is applied during inference.

## Installation

Use Python 3.10–3.12. Run the commands from this repository.

```bash
python -m pip install -e .
```

For CUDA, install the PyTorch build compatible with your GPU and driver. Install the additional training dependencies with `python -m pip install -e '.[train]'`.

## Checkpoint

Use the Sem+Edge model checkpoint from epoch 7, step 280252. Its expected size and SHA-256 are recorded in [weights/manifest.json](weights/manifest.json). Place the file at `weights/pixerc-sem-edge-epoch7.pt` or pass its path to the CLI. The download URL is pending.

## Single-image inference

```bash
pixerc-infer \
  --config configs/sem_edge.yaml \
  --checkpoint weights/pixerc-sem-edge-epoch7.pt \
  --input input.png \
  --output output/result.png
```

The command crops and resizes the RGB input to 512 × 512. It uses CUDA when available, then MPS, then CPU. Select a device explicitly with `--device`. It loads DINOv2-Base from Hugging Face on first use. Pass `--dino /path/to/dinov2-base` to use a local snapshot offline.

The example uses one rollout step, start time 0.7, and correction strength 1.0. Change these with `--steps`, `--start-time`, and `--strength`. The generator draws input-independent noise from the CLI seed. The paper's benchmark derived per-image seeds from dataset identifiers and used experiment-specific rollout settings.

## Training

Prepare the clean ImageNet training split as `data/imagenet/train/<class>/<image>`. To use a different location, set `dataset.root` in `configs/sem_edge.yaml`. The supplied configuration uses the model size, global batch size, JVP microbatch size, and losses recorded for the paper's checkpoint. It starts a fresh seven-epoch run. For offline training, point `semantic.dino_model_name` and `loss.convnext_model_name` at local snapshots and cache the VGG backbone used by LPIPS.

```bash
python -m pip install -e '.[train]'
torchrun --standalone --nproc-per-node=2 -m pixerc.main \
  --config configs/sem_edge.yaml \
  --workdir runs/sem-edge
```

The training loop requires CUDA. The paper used two NVIDIA RTX PRO 6000 GPUs with 96 GB per GPU. The configuration uses JVP Flash Attention. To use native math SDPA for the exact JVP, set `training.jvp_attention_backend: native`. This backend can use more memory.

Each run writes the effective configuration, TensorBoard logs, resumable training checkpoints, and `best_checkpoints/checkpoint_best_train_loss_rank1.pt`. For resume, set `resume.enabled` and `resume.checkpoint` to a trusted full training checkpoint from your run.

## Dependencies and licensing

The packages and models below are obtained from their upstream projects.

- [DINOv2-Base](https://huggingface.co/facebook/dinov2-base) provides semantic features for training and inference.
- [ConvNeXt V2 Base](https://huggingface.co/facebook/convnextv2-base-22k-224) and [LPIPS](https://github.com/richzhang/PerceptualSimilarity) provide training losses.
- [JVP Flash Attention](https://github.com/amorehead/jvp_flash_attention) provides the CUDA training backend.
- See the PixERC paper for the image-prior architecture and its references.

The PixERC code and checkpoint release licenses are pending author confirmation.
