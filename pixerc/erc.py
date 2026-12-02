"""Endpoint-response correction for the frozen PixERC image prior."""

from __future__ import annotations

from contextlib import nullcontext
import math

import torch


PROBE_TIMES = (0.72, 0.80, 0.88)
PROBES_PER_TIME = 4
GUIDANCE_SCALE = 1.2


def _geometric_median(probes: list[torch.Tensor]) -> torch.Tensor:
    """Apply the equal-weight Weiszfeld iteration used for the paper."""
    shape = probes[0].shape
    points = torch.cat(probes, dim=0).flatten(1)
    weights = torch.full((len(probes),), 1.0 / len(probes), dtype=torch.float32)
    weights = weights / weights.sum()
    estimate = (points * weights[:, None]).sum(dim=0)
    for _ in range(32):
        distances = torch.linalg.vector_norm(points - estimate, dim=1).clamp_min(1e-8)
        nearest = distances.argmin()
        if distances[nearest].item() <= 1e-5:
            return points[nearest].reshape(shape)
        coefficients = weights / distances
        updated = (points * coefficients[:, None]).sum(dim=0) / coefficients.sum().clamp_min(1e-8)
        relative_change = (updated - estimate).norm() / estimate.norm().clamp_min(1e-8)
        estimate = updated
        if relative_change.item() <= 1e-5:
            break
    return estimate.reshape(shape)


class PixERC:
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        noise_scale: float,
        time_floor: float,
        amp_dtype: torch.dtype | None = None,
    ):
        self.model = model.eval()
        self.noise_scale = noise_scale
        self.time_floor = time_floor
        self.amp_dtype = amp_dtype

    def _predict(self, image, time, interval, semantic, edges, *, probe=False, drop_semantic=False):
        device = image.device
        drop_mask = torch.ones(len(image), dtype=torch.bool, device=device) if drop_semantic else None
        precision = nullcontext()
        if self.amp_dtype is not None and device.type == "cuda":
            precision = torch.autocast(device_type="cuda", dtype=self.amp_dtype)
        with precision:
            output = self.model(
                x=image,
                t=time,
                h=interval,
                sem_tokens=semantic,
                sem_drop_mask=drop_mask,
                edge_map=edges,
                return_v=probe,
            )
        return output["x_hat_v" if probe else "x_hat_u"].float()

    def _correction(self, observed, semantic, edges, draws, probe_batch_size):
        # CPU noise provides the same seeded sampling across supported execution devices.
        device = observed.device
        times = [time for time in PROBE_TIMES for _ in range(PROBES_PER_TIME)]
        responses = []
        for start in range(0, len(times), probe_batch_size):
            batch = times[start : start + probe_batch_size]
            time = torch.tensor(batch, dtype=torch.float32, device=device)
            time_image = time[:, None, None, None]
            noise = torch.cat([draws() for _ in batch]).to(device)
            probe = (1.0 - time_image) * observed + time_image * (self.noise_scale * noise)
            response = self._predict(
                probe,
                time,
                time,
                semantic.expand(len(batch), -1, -1),
                edges.expand(len(batch), -1, -1, -1) if edges is not None else None,
                probe=True,
            )
            normalized = (response - observed) / time_image.clamp_min(self.time_floor)
            responses.extend(normalized.cpu().split(1))
        return _geometric_median(responses).to(device)

    @torch.inference_mode()
    def generate(
        self,
        observed: torch.Tensor,
        semantic: torch.Tensor,
        edges: torch.Tensor | None,
        *,
        seed: int = 42,
        start_time: float = 0.7,
        steps: int = 1,
        strength: float = 1.0,
        probe_batch_size: int = 1,
    ) -> torch.Tensor:
        """Regenerate one RGB image in [-1, 1] using its semantic and edge conditions."""
        if observed.ndim != 4 or observed.shape[:2] != (1, 3):
            raise ValueError("Expected one RGB image tensor with shape (1, 3, H, W).")
        if steps < 1 or probe_batch_size < 1:
            raise ValueError("steps and probe_batch_size must be positive.")
        if not self.time_floor < start_time <= 1.0 or start_time / steps <= self.time_floor:
            raise ValueError("Choose a start time in (time_floor, 1] and steps above the time floor.")
        if not math.isfinite(strength):
            raise ValueError("strength must be finite.")

        generator = torch.Generator(device="cpu").manual_seed(seed)

        def draw_noise():
            return torch.randn(observed.shape, generator=generator, dtype=torch.float32)

        correction = self._correction(observed, semantic, edges, draw_noise, probe_batch_size)
        noise = draw_noise().to(observed.device)
        state = (1.0 - start_time) * observed + start_time * (self.noise_scale * noise)

        for step in range(steps):
            time = start_time * (steps - step) / steps
            target = start_time * (steps - step - 1) / steps
            time_arg = observed.new_tensor([time])
            interval = observed.new_tensor([time - target])
            conditional = self._predict(state, time_arg, interval, semantic, edges)
            unconditional = self._predict(state, time_arg, interval, semantic, edges, drop_semantic=True)
            time_safe = max(time, self.time_floor)
            cond_velocity = (state - conditional) / time_safe
            uncond_velocity = (state - unconditional) / time_safe
            guided = uncond_velocity + GUIDANCE_SCALE * (cond_velocity - uncond_velocity)
            endpoint = state - time_safe * guided
            correction_scale = strength * (time_safe / start_time)
            corrected = (endpoint + correction_scale * correction).clamp(-1.0, 1.0)
            ratio = target / time_safe
            state = ratio * state + (1.0 - ratio) * corrected
        return state.float().clamp(-1.0, 1.0)
