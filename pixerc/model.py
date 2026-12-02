from __future__ import annotations

from types import SimpleNamespace

from pixerc.models import PixERCBackbone


def as_namespace(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: as_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [as_namespace(v) for v in obj]
    return obj


def build_model(cfg) -> PixERCBackbone:
    m = cfg.model
    spatial = getattr(cfg, "spatial", None)
    enable_edge = bool(getattr(spatial, "enable_edge", False)) if spatial is not None else False
    edge_channels = int(getattr(spatial, "edge_channels", 64)) if spatial is not None else 64
    return PixERCBackbone(
        input_size=int(m.input_size),
        patch_size=int(m.patch_size),
        in_channels=int(m.in_channels),
        hidden_size=int(m.hidden_size),
        pixel_dim=int(m.pixel_dim),
        patch_depth=int(m.patch_depth),
        pixel_depth=int(m.pixel_depth),
        pixel_head_depth=int(m.pixel_head_depth),
        num_heads=int(m.num_heads),
        pixel_num_heads=int(m.pixel_num_heads),
        mlp_ratio=float(m.mlp_ratio),
        sem_in_dim=int(m.sem_in_dim),
        sem_num_tokens=int(getattr(m, "sem_num_tokens", 64)),
        sem_pool_num_heads=int(getattr(m, "sem_pool_num_heads", 12)),
        enable_edge_cond=enable_edge,
        edge_channels=edge_channels,
        use_qknorm=bool(m.use_qknorm),
        use_swiglu=bool(m.use_swiglu),
        use_rope=bool(m.use_rope),
        use_rmsnorm=bool(m.use_rmsnorm),
        use_checkpoint=bool(m.use_checkpoint),
        null_token_learnable=bool(m.null_token_learnable),
    )
