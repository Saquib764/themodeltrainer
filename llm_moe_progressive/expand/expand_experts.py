"""Double the experts and top-k of a MoE checkpoint without changing its routers' logits."""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, replace
from typing import Any

import torch

from config import Config, ModelSettings

if __package__:
    from .moe_expansion import expand_checkpoint, noisy_copy, run_expansion, validate_same_width
else:
    from moe_expansion import expand_checkpoint, noisy_copy, run_expansion, validate_same_width


_EXPERT = re.compile(r"(.+\.mlp\.experts\.)(\d+)(\..+)")
_ROUTER = re.compile(r".+\.mlp\.routers\.\d+\.(weight|bias)")


def expanded_expert_preset(source_yaml: dict[str, Any], source: ModelSettings) -> dict[str, Any]:
    if not source.moe.enabled:
        raise ValueError(f"models.{source.name} must be a MoE preset to expand its experts")
    target = copy.deepcopy(source_yaml)
    target["moe"] = asdict(replace(
        source.moe, num_experts=source.moe.num_experts * 2, top_k=source.moe.top_k * 2,
    ))
    return target


def _validate_target(source: ModelSettings, target: ModelSettings) -> None:
    for field in ("num_experts", "top_k"):
        expected = 2 * getattr(source.moe, field)
        if getattr(target.moe, field) != expected:
            raise ValueError(f"models.{target.name}.moe.{field} must be {expected} (2× source)")
    validate_same_width(source, target)


def expand_expert_weights(
    weights: dict[str, torch.Tensor], *, n_experts: int, seed: int,
) -> dict[str, torch.Tensor]:
    """Keep expert i and append its copy at i + n_experts; use the same order for router rows."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    expanded = dict(weights)
    for name in sorted(weights):
        tensor = weights[name]
        expert = _EXPERT.fullmatch(name)
        if expert:
            prefix, index, suffix = expert.groups()
            copied_name = f"{prefix}{int(index) + n_experts}{suffix}"
            expanded[copied_name] = noisy_copy(tensor, generator) if suffix.endswith(".weight") else tensor.clone()
        elif _ROUTER.fullmatch(name):
            expanded[name] = torch.cat((tensor, tensor), dim=0)
    return expanded


def _expand_router_slot(name: str, param: torch.nn.Parameter, slot: dict[str, Any]) -> dict[str, Any]:
    if not _ROUTER.fullmatch(name):
        return slot
    return {
        key: torch.cat((value, value), dim=0) if torch.is_tensor(value) and value.shape == param.shape else value
        for key, value in slot.items()
    }


def expand_checkpoint_payload(
    payload: dict[str, Any], *, source: ModelSettings, target: ModelSettings, cfg: Config,
    infer_loops: tuple[int, ...], seed: int = 0,
) -> dict[str, Any]:
    if not source.moe.enabled:
        raise ValueError(f"models.{source.name} must be a MoE preset to expand its experts")
    _validate_target(source, target)
    return expand_checkpoint(
        payload, source=source, target=target, cfg=cfg, infer_loops=infer_loops,
        expand_weights=lambda weights: expand_expert_weights(weights, n_experts=source.moe.num_experts, seed=seed),
        expand_slot=_expand_router_slot,
    )


def main(argv: list[str] | None = None) -> None:
    run_expansion(
        argv, description="Double MoE expert count and top-k in a checkpoint",
        make_preset=expanded_expert_preset, expand_payload=expand_checkpoint_payload,
        summarize=lambda src, dst: (
            f"experts {src.moe.num_experts} → {dst.moe.num_experts}; top_k {src.moe.top_k} → {dst.moe.top_k}"
        ),
    )


if __name__ == "__main__":
    main()
