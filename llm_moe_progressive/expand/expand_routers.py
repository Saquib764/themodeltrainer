"""Append a perturbed copy of the last router to every recurrent MoE block."""

from __future__ import annotations

import copy
import re
from dataclasses import asdict, replace
from typing import Any

import torch

from config import Config, ModelSettings

if __package__:
    from .moe_expansion import core_metadata, expand_checkpoint, noisy_copy, run_expansion, validate_same_width
else:
    from moe_expansion import core_metadata, expand_checkpoint, noisy_copy, run_expansion, validate_same_width


_CORE_ROUTER = re.compile(r"(cores\.(\d+)\.stack\.blocks\.\d+\.mlp\.routers\.)(\d+)(\.weight|\.bias)")


def _core_router_counts(model: ModelSettings) -> tuple[int, ...]:
    return tuple(spec.num_routers or model.moe.num_routers for spec in model.cores)


def expanded_router_preset(source_yaml: dict[str, Any], source: ModelSettings) -> dict[str, Any]:
    if not source.moe.enabled:
        raise ValueError(f"models.{source.name} must be a MoE preset to expand its routers")
    target = copy.deepcopy(source_yaml)
    target["moe"] = asdict(replace(source.moe, num_routers=source.moe.num_routers + 1))
    if any(spec.num_routers is not None for spec in source.cores):
        target["cores"] = [
            core_metadata(replace(spec, num_routers=spec.num_routers + 1))
            if spec.num_routers is not None else core_metadata(spec)
            for spec in source.cores
        ]
    return target


def _validate_target(source: ModelSettings, target: ModelSettings) -> None:
    validate_same_width(source, target)
    for field in ("num_experts", "top_k"):
        if getattr(source.moe, field) != getattr(target.moe, field):
            raise ValueError(f"models.{target.name}.moe.{field} must match source for router expansion")
    if (
        source.prelude != target.prelude
        or source.coda != target.coda
        or tuple(c.layers for c in source.cores) != tuple(c.layers for c in target.cores)
    ):
        raise ValueError("router expansion must preserve the number of layers in every segment")
    for i, (old, new) in enumerate(zip(_core_router_counts(source), _core_router_counts(target), strict=True)):
        if new != old + 1:
            raise ValueError(f"models.{target.name}.cores[{i}] must have {old + 1} routers per layer (got {new})")


def expand_router_weights(
    weights: dict[str, torch.Tensor], *, core_router_counts: tuple[int, ...], seed: int,
) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    expanded = dict(weights)
    for name in sorted(weights):
        match = _CORE_ROUTER.fullmatch(name)
        if match:
            prefix, core, index, suffix = match.groups()
            n_routers = core_router_counts[int(core)]
            if int(index) == n_routers - 1:
                tensor = weights[name]
                expanded[f"{prefix}{n_routers}{suffix}"] = (
                    noisy_copy(tensor, generator) if suffix == ".weight" else tensor.clone()
                )
    return expanded


def expand_checkpoint_payload(
    payload: dict[str, Any], *, source: ModelSettings, target: ModelSettings, cfg: Config,
    infer_loops: tuple[int, ...], seed: int = 0,
) -> dict[str, Any]:
    if not source.moe.enabled:
        raise ValueError(f"models.{source.name} must be a MoE preset to expand its routers")
    _validate_target(source, target)
    counts = _core_router_counts(source)
    return expand_checkpoint(
        payload, source=source, target=target, cfg=cfg, infer_loops=infer_loops,
        expand_weights=lambda weights: expand_router_weights(weights, core_router_counts=counts, seed=seed),
    )


def main(argv: list[str] | None = None) -> None:
    run_expansion(
        argv, description="Append one router to every recurrent MoE block",
        make_preset=expanded_router_preset, expand_payload=expand_checkpoint_payload,
        summarize=lambda src, dst: (
            f"routers per layer by core: {list(_core_router_counts(src))} → {list(_core_router_counts(dst))}"
        ),
    )


if __name__ == "__main__":
    main()
