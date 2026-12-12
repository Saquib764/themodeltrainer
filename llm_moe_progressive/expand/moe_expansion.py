"""Shared checkpoint and CLI helpers for progressive MoE expansion."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
import yaml
from torch.optim import AdamW

from config import (
    CONFIG_PATH,
    MODEL_DEFAULTS_KEY,
    Config,
    CoreSpec,
    ModelSettings,
    _parse_model_preset,
    infer_core_loops_from_checkpoint_or_config,
    load_config,
    merged_model_preset_raw,
    resolve_infer_core_loops,
)
from model import ARCHITECTURE, build_model, model_state_dict_for_load, validate_checkpoint_arch
from train import _param_groups

if __package__:
    from .expand_depth import _copy_optimizer_groups, _zero_optimizer_slot
else:
    from expand_depth import _copy_optimizer_groups, _zero_optimizer_slot


def noisy_copy(weight: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    wide = weight.detach().to(dtype=dtype)
    std = wide.std(correction=0) * 0.01
    noise = torch.randn(wide.shape, dtype=dtype, generator=generator, device="cpu").to(wide.device)
    return (wide + noise * std).to(weight.dtype)


def core_metadata(spec: CoreSpec) -> dict[str, Any]:
    result = {"layers": spec.layers, "loops_train": list(spec.loops_train)}
    if spec.num_routers is not None:
        result["num_routers"] = spec.num_routers
    return result


def validate_same_width(source: ModelSettings, target: ModelSettings) -> None:
    for field in ("d_model", "d_ff", "n_head", "vocab_size", "bias", "norm", "pos_encoding", "rope_theta"):
        if getattr(source, field) != getattr(target, field):
            raise ValueError(f"models.{target.name}.{field} must match source for MoE expansion")


def expand_checkpoint(
    payload: dict[str, Any], *, source: ModelSettings, target: ModelSettings, cfg: Config,
    infer_loops: tuple[int, ...],
    expand_weights: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]],
    expand_slot: Callable[[str, torch.nn.Parameter, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    validate_checkpoint_arch(payload, replace(cfg, model=source))
    weights = model_state_dict_for_load(payload["model"])
    # Assign checkpoint tensors directly to avoid allocating another full pair of models.
    with torch.device("meta"):
        src_model = build_model(source, infer_core_loops=infer_loops)
        dst_model = build_model(target, infer_core_loops=infer_loops)
    src_model.load_state_dict(weights, strict=True, assign=True)
    expanded = expand_weights(weights)
    dst_model.load_state_dict(expanded, strict=True, assign=True)
    result = {
        **payload,
        "architecture": ARCHITECTURE,
        "model_size": target.name,
        "model": expanded,
        "moe": asdict(target.moe),
        "infer_core_loops": list(infer_loops),
        "cores": [core_metadata(spec) for spec in target.cores],
    }
    if isinstance(payload.get("optimizer"), dict):
        opt_src = AdamW(_param_groups(src_model, cfg))
        opt_src.load_state_dict(payload["optimizer"])
        opt_dst = AdamW(_param_groups(dst_model, cfg))
        groups = _copy_optimizer_groups(opt_dst, opt_src)
        src_params = dict(src_model.named_parameters())
        for name, param in dst_model.named_parameters():
            if name not in src_params:
                opt_dst.state[param] = _zero_optimizer_slot(None, param, groups[param])
                continue
            src_param = src_params[name]
            old_slot = opt_src.state.get(src_param)
            if old_slot is not None:
                opt_dst.state[param] = expand_slot(name, src_param, old_slot) if expand_slot else old_slot
        result["optimizer"] = opt_dst.state_dict()
    validate_checkpoint_arch(result, replace(cfg, model=target))
    return result


def _save_checkpoint(payload: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".pt", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def run_expansion(
    argv: list[str] | None, *, description: str,
    make_preset: Callable[[dict[str, Any], ModelSettings], dict[str, Any]],
    expand_payload: Callable[..., dict[str, Any]],
    summarize: Callable[[ModelSettings, ModelSettings], str],
) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-preset", required=True)
    parser.add_argument("--target-preset", required=True)
    parser.add_argument("--output", type=Path, help="Defaults to last_<target-preset>.pt beside the source")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the copied weights' Gaussian noise")
    parser.add_argument("--write-config", action="store_true", help="Save the target preset and its inference loops")
    args = parser.parse_args(argv)

    ckpt = args.checkpoint.resolve()
    source_name = args.source_preset.strip().lower()
    target_name = args.target_preset.strip().lower()
    if not target_name or target_name in (MODEL_DEFAULTS_KEY, source_name):
        parser.error("--target-preset must differ from the source and must not be 'defaults'")
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    output = args.output.resolve() if args.output else ckpt.with_name(f"last_{target_name}.pt")
    for protected in (ckpt, args.config.resolve()):
        if output.resolve() == protected or (output.exists() and protected.exists() and output.samefile(protected)):
            parser.error(f"output would overwrite an input file: {protected}")

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    models = raw["models"]
    source = _parse_model_preset(source_name, merged_model_preset_raw(models, source_name))
    added_preset = target_name not in models
    if added_preset:
        models[target_name] = make_preset(models[source_name], source)
    target = _parse_model_preset(target_name, merged_model_preset_raw(models, target_name))
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    infer = raw.get("infer") or {}
    source_loops = infer_core_loops_from_checkpoint_or_config(
        payload=payload, n_cores=source.n_cores,
        preset_loops=resolve_infer_core_loops(infer, source_name, source),
    )
    loops_map = infer.get("core_loops")
    target_loops = (
        resolve_infer_core_loops(infer, target_name, target)
        if isinstance(loops_map, dict) and target_name in loops_map else source_loops
    )
    if args.write_config and loops_map is not None and not isinstance(loops_map, dict):
        parser.error("--write-config requires infer.core_loops to be a per-preset mapping")

    result = expand_payload(
        payload, source=source, target=target, cfg=load_config(args.config),
        infer_loops=target_loops, seed=args.seed,
    )
    _save_checkpoint(result, output)
    print(f"saved → {output} ({summarize(source, target)})", flush=True)

    if args.write_config and (added_preset or not isinstance(loops_map, dict) or target_name not in loops_map):
        infer["core_loops"] = {**(loops_map or {}), target_name: list(target_loops)}
        raw["infer"] = infer
        args.config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        print(f"config: saved models.{target_name} and its inference loops", flush=True)
