"""Regenerate a single input image with the frozen PixERC model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
import yaml

from pixerc.erc import PixERC
from pixerc.model import as_namespace, build_model
from pixerc.utils.dino_encoder import DinoEncoder, DinoEncoderConfig
from pixerc.utils.edge import sobel_edge_map


def _device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_image(path: Path, size: int, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        square = ImageOps.fit(image.convert("RGB"), (size, size), method=Image.Resampling.BICUBIC)
    pixels = np.asarray(square, dtype=np.float32)
    return (torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0) / 255.0 * 2.0 - 1.0).to(device)


def _load_model(config, checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    model = build_model(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval().to(device)


def _prepare_conditions(config, image, device, dino_reference):
    encoder = DinoEncoder(
        DinoEncoderConfig(
            model_name=dino_reference or config.semantic.dino_model_name,
            use_dense=config.semantic.dino_use_dense,
            image_size=config.semantic.dino_image_size,
        ),
        device=device,
    )
    semantic = encoder.encode(image).float()
    if semantic.shape[-1] != config.model.sem_in_dim:
        raise ValueError("The DINOv2 feature dimension does not match the PixERC model configuration.")
    edges = None
    if config.spatial.enable_edge:
        edges = sobel_edge_map(
            image, blur_sigma=config.spatial.edge_blur_sigma, threshold=config.spatial.edge_threshold
        ).float()
    return semantic, edges


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="PixERC model configuration")
    parser.add_argument("--checkpoint", type=Path, required=True, help="PixERC model-only .pt checkpoint")
    parser.add_argument("--input", type=Path, required=True, help="Input image")
    parser.add_argument("--output", type=Path, required=True, help="Output image, e.g. output.png")
    parser.add_argument("--dino", help="Optional local DINOv2 snapshot or Hugging Face model ID")
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:N, mps, or cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-time", type=float, default=0.7)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--probe-batch-size", type=int, default=1)
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files.")
    with args.config.open(encoding="utf-8") as file:
        config = as_namespace(yaml.safe_load(file))
    device = _device(args.device)
    image = _load_image(args.input, config.model.input_size, device)
    model = _load_model(config, args.checkpoint, device)
    semantic, edges = _prepare_conditions(config, image, device, args.dino)
    amp_dtype = None
    if device.type == "cuda" and config.training.use_amp:
        amp_dtype = torch.bfloat16 if config.training.amp_dtype == "bf16" else torch.float16
    regenerate = PixERC(
        model,
        noise_scale=config.training.noise_scale,
        time_floor=config.training.t_eps,
        amp_dtype=amp_dtype,
    )
    result = regenerate.generate(
        image,
        semantic,
        edges,
        seed=args.seed,
        start_time=args.start_time,
        steps=args.steps,
        strength=args.strength,
        probe_batch_size=args.probe_batch_size,
    )
    pixels = ((result[0].cpu().permute(1, 2, 0) + 1.0) * 0.5 * 255.0).round().to(torch.uint8).numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(args.output)
    print(f"Saved {args.output} ({device})")


if __name__ == "__main__":
    main()
