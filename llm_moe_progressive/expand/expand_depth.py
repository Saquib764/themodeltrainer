"""Expand a Parcae checkpoint: duplicate each recurrent core.

Example: cores [A, B] → [A, A', B, B'].
Original cores (even indices 2i) keep weights and AdamW state; copied cores (odd indices 2i+1)
copy weights except ``attn.out_proj`` and all MoE expert ``down`` projections, which are
zero-initialized. Copied cores start with zeroed AdamW state.

    uv run python expand/expand_depth.py \\
        --checkpoint training_session/last.pt \\
        --source-preset tiny \\
        --target-preset tiny1 \\
        --write-config

The source checkpoint and preset are unchanged. Default output: same folder as --checkpoint,
``last_<target-preset>.pt`` (e.g. training_session/last_tiny1.pt). Existing optimizer states
preserved; copied core optimizer states zero-initialized; grads cleared.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.optim import AdamW

from config import (
    CONFIG_PATH,
    MODEL_DEFAULTS_KEY,
    _parse_model_preset,
    infer_core_loops_from_checkpoint_or_config,
    list_model_preset_names,
    load_config,
    merged_model_preset_raw,
    resolve_infer_core_loops,
)
from model import ARCHITECTURE, build_model, model_state_dict_for_load
from train import _param_groups


def _duplicate_core_specs(cores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expanded: list[dict[str, Any]] = []
    for spec in cores:
        entry = copy.deepcopy(spec)
        expanded.append(entry)
        expanded.append(copy.deepcopy(spec))
    return expanded


def expand_preset_dict(
    preset: dict[str, Any],
    *,
    merged: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a new preset with each core entry listed twice (layers + loops_train preserved)."""
    out = copy.deepcopy(preset)
    if merged is not None and "n_head" in merged:
        out["n_head"] = int(merged["n_head"])
    cores_raw = out.get("cores")
    if not isinstance(cores_raw, list) or not cores_raw:
        raise ValueError("preset.cores must be a non-empty list")
    out["cores"] = _duplicate_core_specs(cores_raw)
    return out


def expand_infer_loops(loops: list[int] | tuple[int, ...]) -> list[int]:
    expanded: list[int] = []
    for k in loops:
        expanded.extend([int(k), int(k)])
    return expanded


def _parse_core_param_key(name: str) -> tuple[int, str] | None:
    prefix = "cores."
    if not name.startswith(prefix):
        return None
    rest = name[len(prefix) :]
    idx_str, _, suffix = rest.partition(".")
    if not idx_str.isdigit() or not suffix:
        return None
    return int(idx_str), suffix


def _is_copied_core_param(name: str) -> bool:
    parsed = _parse_core_param_key(name)
    return parsed is not None and (parsed[0] % 2 == 1)


def _zero_copied_projection(name: str) -> bool:
    parts = name.split(".")
    if parts[-1] not in ("weight", "bias"):
        return False
    return parts[-3:-1] == ["attn", "out_proj"] or (
        len(parts) >= 5
        and parts[-5:-3] == ["mlp", "experts"]
        and parts[-3].isdigit()
        and parts[-2] == "down"
    )


def expand_model_state_dict(state: dict[str, torch.Tensor], *, n_source_cores: int) -> dict[str, torch.Tensor]:
    """Keep even cores unchanged; zero residual output projections on the copies."""
    out: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        parsed = _parse_core_param_key(key)
        if parsed is None:
            out[key] = tensor.detach().clone()
            continue
        src_idx, suffix = parsed
        if src_idx >= n_source_cores:
            raise ValueError(f"unexpected core index {src_idx} in state dict (n_source_cores={n_source_cores})")
        out[f"cores.{2 * src_idx}.{suffix}"] = tensor.detach().clone()
        copy_tensor = torch.zeros_like(tensor) if _zero_copied_projection(suffix) else tensor.detach().clone()
        out[f"cores.{2 * src_idx + 1}.{suffix}"] = copy_tensor
    return out


def _source_param_name_for_target(target_name: str) -> str:
    parsed = _parse_core_param_key(target_name)
    if parsed is None:
        return target_name
    idx, suffix = parsed
    return f"cores.{idx // 2}.{suffix}"


def _zero_optimizer_slot(
    slot: dict[str, Any] | None, param: torch.nn.Parameter, group: dict[str, Any]
) -> dict[str, Any]:
    if not slot:
        # AdamW may not have seen a gradient for this expert or router yet.
        fused = group.get("fused")
        step_device = param.device if fused or group.get("capturable") else "cpu"
        step_dtype = torch.float64 if not fused and torch.get_default_dtype() == torch.float64 else torch.float32
        slot = {
            "step": torch.zeros((), device=step_device, dtype=step_dtype),
            "exp_avg": torch.zeros_like(param),
            "exp_avg_sq": torch.zeros_like(param),
        }
        if group.get("amsgrad"):
            slot["max_exp_avg_sq"] = torch.zeros_like(param)
        return slot
    zeroed: dict[str, Any] = {}
    for key, value in slot.items():
        if torch.is_tensor(value):
            zeroed[key] = torch.zeros_like(value)
        elif key == "step":
            zeroed[key] = 0
        else:
            zeroed[key] = value
    return zeroed


def _copy_optimizer_groups(opt_dst: AdamW, opt_src: AdamW) -> dict[torch.nn.Parameter, dict[str, Any]]:
    group_for_param = {}
    for g_dst, g_src in zip(opt_dst.param_groups, opt_src.param_groups, strict=True):
        g_dst.update({key: value for key, value in g_src.items() if key != "params"})
        group_for_param.update((param, g_dst) for param in g_dst["params"])
    return group_for_param


def _validate_depth_optimizer_slot(
    name: str, src_slot: dict[str, Any] | None, dst_slot: dict[str, Any] | None, *, is_copy: bool
) -> None:
    if not is_copy and src_slot is None:
        if dst_slot is not None:
            raise ValueError(f"previously unused parameter {name!r} acquired optimizer state")
        return
    if dst_slot is None:
        raise ValueError(f"missing expanded optimizer state for {name!r}")
    source = src_slot or {}
    if is_copy:
        expected_keys = source.keys() | {"step", "exp_avg", "exp_avg_sq"}
        valid_keys = expected_keys <= dst_slot.keys()
    else:
        valid_keys = source.keys() == dst_slot.keys()
    if not valid_keys:
        raise ValueError(f"invalid optimizer state keys for {name!r}")
    for key, dst_val in dst_slot.items():
        if is_copy and (torch.is_tensor(dst_val) or key == "step"):
            nonzero = bool(torch.count_nonzero(dst_val)) if torch.is_tensor(dst_val) else dst_val != 0
            if nonzero:
                raise ValueError(f"copied param {name!r} optimizer {key!r} is not zero")
        else:
            src_val = source[key]
            unchanged = torch.equal(dst_val, src_val) if torch.is_tensor(src_val) else dst_val == src_val
            if not unchanged:
                raise ValueError(f"optimizer state {key!r} for {name!r} was not preserved")


def _write_infer_core_loops_entry(
    config_path: Path,
    *,
    source_name: str,
    target_name: str,
    source_loops: list[int],
    target_loops: list[int],
    overwrite: bool = False,
) -> list[int]:
    """Write target preset infer loops into infer.core_loops YAML map."""
    target_list = [int(x) for x in target_loops]
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    infer = raw.setdefault("infer", {})
    loops_map = infer.get("core_loops")
    if loops_map is None:
        loops_map = {}
    elif not isinstance(loops_map, dict):
        raise ValueError(
            "infer.core_loops must be a mapping of preset name → [loops]; "
            "replace the flat list in config.yaml"
        )
    src_key = source_name.strip().lower()
    tgt_key = target_name.strip().lower()
    if src_key not in loops_map:
        loops_map[src_key] = [int(x) for x in source_loops]
    if tgt_key in loops_map and not overwrite:
        existing = loops_map[tgt_key]
        existing_list = (
            [int(existing)] * len(target_list)
            if isinstance(existing, int)
            else [int(x) for x in existing]
        )
        if len(existing_list) != len(target_list):
            raise ValueError(
                f"infer.core_loops[{tgt_key!r}] length {len(existing_list)} != expected {len(target_list)}"
            )
        print(f"config: infer.core_loops[{tgt_key!r}] already exists — leaving unchanged", flush=True)
        return existing_list
    loops_map[tgt_key] = target_list
    infer["core_loops"] = loops_map
    config_path.write_text(yaml.dump(raw, sort_keys=False, default_flow_style=False), encoding="utf-8")
    print(f"config: infer.core_loops[{tgt_key!r}] = {target_list}", flush=True)
    return target_list


def _write_infer_core_loops_map(
    config_path: Path,
    *,
    source_name: str,
    target_name: str,
    source_loops: list[int],
) -> list[int]:
    """Duplicate source infer loops for target preset in infer.core_loops YAML map."""
    return _write_infer_core_loops_entry(
        config_path,
        source_name=source_name,
        target_name=target_name,
        source_loops=source_loops,
        target_loops=expand_infer_loops(source_loops),
        overwrite=True,
    )


def expand_optimizer_and_scaler(
    *,
    cfg,
    source_payload: dict[str, Any],
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    copy_scaler: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Preserve AdamW slots on existing params; zero-init slots on copied cores; clear grads."""
    opt_raw = source_payload.get("optimizer")
    if not isinstance(opt_raw, dict):
        return None, source_payload.get("scaler") if copy_scaler else None

    opt_src = AdamW(
        _param_groups(source_model, cfg),
        lr=cfg.train.learning_rate,
        betas=cfg.train.betas,
        eps=cfg.train.eps,
    )
    opt_src.load_state_dict(opt_raw)

    opt_dst = AdamW(
        _param_groups(target_model, cfg),
        lr=cfg.train.learning_rate,
        betas=cfg.train.betas,
        eps=cfg.train.eps,
    )

    group_for_param = _copy_optimizer_groups(opt_dst, opt_src)
    src_by_name = dict(source_model.named_parameters())
    for tgt_name, tgt_param in target_model.named_parameters():
        src_name = _source_param_name_for_target(tgt_name)
        try:
            src_param = src_by_name[src_name]
        except KeyError as exc:
            raise KeyError(f"no source param for expanded {tgt_name!r} (expected {src_name!r})") from exc
        slot = opt_src.state.get(src_param)
        if _is_copied_core_param(tgt_name):
            opt_dst.state[tgt_param] = _zero_optimizer_slot(slot, tgt_param, group_for_param[tgt_param])
        elif slot is not None:
            opt_dst.state[tgt_param] = {
                key: value.clone() if torch.is_tensor(value) else value for key, value in slot.items()
            }

    target_model.zero_grad(set_to_none=True)
    scaler_out = source_payload.get("scaler") if copy_scaler else None
    return opt_dst.state_dict(), scaler_out if isinstance(scaler_out, dict) else None


def _validate_depth_expanded(
    *,
    source_state: dict[str, torch.Tensor],
    expanded_state: dict[str, torch.Tensor],
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    source_opt_raw: dict[str, Any] | None,
    target_opt_raw: dict[str, Any] | None,
    cfg,
) -> None:
    zeroed_count = 0
    for tgt_name, tgt_tensor in expanded_state.items():
        src_name = _source_param_name_for_target(tgt_name)
        src_tensor = source_state[src_name]
        if _is_copied_core_param(tgt_name) and _zero_copied_projection(tgt_name):
            if torch.count_nonzero(tgt_tensor).item() != 0:
                raise ValueError(f"copied projection {tgt_name!r} is not zero-initialized")
            zeroed_count += 1
        elif not torch.equal(tgt_tensor, src_tensor):
            raise ValueError(f"expanded weight {tgt_name!r} does not match source {src_name!r}")
    if zeroed_count == 0:
        raise ValueError("depth expand did not find any copied output projections to zero-initialize")

    if isinstance(source_opt_raw, dict) and isinstance(target_opt_raw, dict):
        opt_src = AdamW(
            _param_groups(source_model, cfg),
            lr=cfg.train.learning_rate,
            betas=cfg.train.betas,
            eps=cfg.train.eps,
        )
        opt_src.load_state_dict(source_opt_raw)
        opt_dst = AdamW(
            _param_groups(target_model, cfg),
            lr=cfg.train.learning_rate,
            betas=cfg.train.betas,
            eps=cfg.train.eps,
        )
        opt_dst.load_state_dict(target_opt_raw)

        src_by_name = dict(source_model.named_parameters())
        for tgt_name, tgt_param in target_model.named_parameters():
            src_param = src_by_name[_source_param_name_for_target(tgt_name)]
            _validate_depth_optimizer_slot(
                tgt_name,
                opt_src.state.get(src_param),
                opt_dst.state.get(tgt_param),
                is_copy=_is_copied_core_param(tgt_name),
            )


def expand_checkpoint_payload(
    payload: dict[str, Any],
    *,
    target_preset_name: str,
    target_cores_yaml: list[dict[str, Any]],
    source_n_cores: int,
    infer_loops: list[int] | None,
    cfg,
    source_preset_name: str,
    models_block: dict[str, Any],
    infer_section: dict[str, Any],
) -> dict[str, Any]:
    model_state_raw = payload["model"]
    if not isinstance(model_state_raw, dict):
        raise TypeError("checkpoint model entry must be a state dict")
    model_state = model_state_dict_for_load(model_state_raw)
    expanded_model = expand_model_state_dict(model_state, n_source_cores=source_n_cores)

    source_settings = _parse_model_preset(
        source_preset_name, merged_model_preset_raw(models_block, source_preset_name)
    )
    if target_preset_name not in models_block:
        raise ValueError(f"models.{target_preset_name} missing from config (use --write-config)")
    target_settings = _parse_model_preset(
        target_preset_name, merged_model_preset_raw(models_block, target_preset_name)
    )
    ckpt_n_head = payload.get("n_head")
    if ckpt_n_head is not None and int(ckpt_n_head) != source_settings.n_head:
        raise ValueError(
            f"checkpoint n_head={ckpt_n_head} != source preset {source_preset_name!r} n_head={source_settings.n_head}"
        )
    for field in ("d_model", "d_ff", "n_head"):
        if getattr(target_settings, field) != getattr(source_settings, field):
            raise ValueError(
                f"depth expand requires models.{target_preset_name}.{field}={getattr(target_settings, field)} "
                f"to match {source_preset_name}.{field}={getattr(source_settings, field)}"
            )

    new_payload = dict(payload)
    new_payload.pop("tie_embeddings", None)
    new_payload["architecture"] = ARCHITECTURE
    new_payload["model_size"] = target_preset_name
    new_payload["model"] = expanded_model
    new_payload["d_model"] = target_settings.d_model
    new_payload["d_ff"] = target_settings.d_ff
    new_payload["n_head"] = target_settings.n_head
    new_payload["prelude"] = payload.get("prelude")
    new_payload["coda"] = payload.get("coda")
    new_payload["cores"] = [
        {
            "layers": int(c["layers"]),
            "loops_train": list(c["loops_train"]),
            **({"num_routers": int(c["num_routers"])} if c.get("num_routers") is not None else {}),
        }
        for c in target_cores_yaml
    ]
    new_payload["moe"] = asdict(target_settings.moe)
    expanded_infer_list = expand_infer_loops(infer_loops) if infer_loops is not None else None
    if expanded_infer_list is not None:
        new_payload["infer_core_loops"] = expanded_infer_list
    elif isinstance(payload.get("infer_core_loops"), (list, tuple)):
        new_payload["infer_core_loops"] = expand_infer_loops([int(x) for x in payload["infer_core_loops"]])

    source_preset_loops = resolve_infer_core_loops(infer_section, source_preset_name, source_settings)
    src_infer = infer_core_loops_from_checkpoint_or_config(
        payload=payload,
        n_cores=source_n_cores,
        preset_loops=source_preset_loops,
    )
    if expanded_infer_list is not None:
        dst_infer = tuple(int(x) for x in expanded_infer_list)
    elif isinstance(new_payload.get("infer_core_loops"), (list, tuple)):
        dst_infer = tuple(int(x) for x in new_payload["infer_core_loops"])
    else:
        dst_infer = expand_infer_loops(src_infer)

    source_model = build_model(source_settings, infer_core_loops=src_infer)
    target_model = build_model(target_settings, infer_core_loops=dst_infer)
    source_model.load_state_dict(model_state, strict=True)
    target_model.load_state_dict(expanded_model, strict=True)

    opt_dict, scaler_dict = expand_optimizer_and_scaler(
        cfg=cfg,
        source_payload=payload,
        source_model=source_model,
        target_model=target_model,
        copy_scaler=True,
    )
    _validate_depth_expanded(
        source_state=model_state,
        expanded_state=expanded_model,
        source_model=source_model,
        target_model=target_model,
        source_opt_raw=payload.get("optimizer") if isinstance(payload.get("optimizer"), dict) else None,
        target_opt_raw=opt_dict,
        cfg=cfg,
    )
    if opt_dict is not None:
        new_payload["optimizer"] = opt_dict
    else:
        new_payload.pop("optimizer", None)
    if scaler_dict is not None:
        new_payload["scaler"] = scaler_dict
    else:
        new_payload.pop("scaler", None)

    return new_payload


def _load_models_block(config_path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    models = raw.get("models")
    if not isinstance(models, dict):
        raise ValueError(f"{config_path}: models section missing")
    return models


def _validate_target_depth_matches(
    *,
    merged_source: dict[str, Any],
    merged_target: dict[str, Any],
    n_source: int,
    source_name: str,
    target_name: str,
) -> None:
    if len(merged_target.get("cores", [])) != 2 * n_source:
        raise ValueError(
            f"models.{target_name} has {len(merged_target.get('cores', []))} cores; "
            f"expected {2 * n_source} after doubling {source_name}"
        )
    for field in ("d_model", "d_ff", "n_head"):
        if int(merged_target[field]) != int(merged_source[field]):
            raise ValueError(
                f"models.{target_name}.{field}={merged_target[field]}; "
                f"expected {merged_source[field]} (same as {source_name})"
            )


def _write_target_preset(
    config_path: Path,
    *,
    source_name: str,
    target_name: str,
    source_preset_yaml: dict[str, Any],
    merged_source: dict[str, Any],
) -> dict[str, Any]:
    target_preset_yaml = expand_preset_dict(source_preset_yaml, merged=merged_source)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    models = raw.setdefault("models", {})
    if target_name in models and target_name != MODEL_DEFAULTS_KEY:
        merged_target = merged_model_preset_raw(models, target_name)
        _validate_target_depth_matches(
            merged_source=merged_source,
            merged_target=merged_target,
            n_source=len(merged_source["cores"]),
            source_name=source_name,
            target_name=target_name,
        )
        print(f"config: models.{target_name} already exists — leaving yaml preset unchanged", flush=True)
        return models[target_name]
    models[target_name] = target_preset_yaml
    config_path.write_text(yaml.dump(raw, sort_keys=False, default_flow_style=False), encoding="utf-8")
    print(f"config: added models.{target_name} (from {source_name})", flush=True)
    return target_preset_yaml


def _verify_load(
    cfg,
    cfg_path: Path,
    target_name: str,
    checkpoint_path: Path,
    infer_loops: tuple[int, ...],
) -> None:
    models = _load_models_block(cfg_path)
    if target_name not in models:
        raise ValueError(f"cannot verify: models.{target_name} missing from config (use --write-config)")
    target_settings = _parse_model_preset(target_name, merged_model_preset_raw(models, target_name))
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    for key, expected in (
        ("d_model", target_settings.d_model),
        ("d_ff", target_settings.d_ff),
        ("n_head", target_settings.n_head),
    ):
        if key in state and int(state[key]) != expected:
            raise ValueError(
                f"verify: checkpoint {key}={state[key]} != models.{target_name}.{key}={expected}"
            )
    model = build_model(target_settings, infer_core_loops=infer_loops)
    model.load_state_dict(model_state_dict_for_load(state["model"]), strict=True)
    msg = (
        f"verify: loaded {checkpoint_path.name} into {target_name} "
        f"({model.count_parameters():,} params, n_head={target_settings.n_head})"
    )
    opt_raw = state.get("optimizer")
    if isinstance(opt_raw, dict):
        opt = AdamW(
            _param_groups(model, cfg),
            lr=cfg.train.learning_rate,
            betas=cfg.train.betas,
            eps=cfg.train.eps,
        )
        opt.load_state_dict(opt_raw)
        model.zero_grad(set_to_none=True)
        msg += "  optimizer ok  grads cleared"
    print(msg, flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Duplicate each Parcae core into two (copy weights)")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Source .pt (e.g. training_session/last.pt)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Expanded checkpoint path (default: <checkpoint-dir>/last_<target-preset>.pt)",
    )
    parser.add_argument("--source-preset", default="tiny", help="Config preset to expand from")
    parser.add_argument("--target-preset", default="tiny1", help="Name for expanded preset")
    parser.add_argument(
        "--write-config",
        action="store_true",
        help=f"Add models.<target-preset> to config.yaml if missing",
    )
    parser.add_argument(
        "--expand-infer-loops",
        action="store_true",
        help="Duplicate infer loops in checkpoint + infer.core_loops.<target> in config.yaml",
    )
    args = parser.parse_args(argv)

    ckpt_path = args.checkpoint.resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    models = _load_models_block(args.config)
    source_key = args.source_preset.strip().lower()
    try:
        source_preset = models[source_key]
    except KeyError as exc:
        known = ", ".join(list_model_preset_names(models))
        raise ValueError(f"source preset {source_key!r} not in models ({known})") from exc
    if not isinstance(source_preset, dict):
        raise ValueError(f"models.{source_key} must be a mapping")

    merged_source = merged_model_preset_raw(models, source_key)
    cores_raw = merged_source.get("cores")
    if not isinstance(cores_raw, list) or not cores_raw:
        raise ValueError(f"models.{source_key}.cores must be a non-empty list")
    n_source = len(cores_raw)

    target_key = args.target_preset.strip().lower()
    if args.write_config or target_key not in models:
        target_preset = _write_target_preset(
            args.config,
            source_name=source_key,
            target_name=target_key,
            source_preset_yaml=source_preset,
            merged_source=merged_source,
        )
    elif target_key in models:
        target_preset = models[target_key]
        merged_target = merged_model_preset_raw(models, target_key)
        _validate_target_depth_matches(
            merged_source=merged_source,
            merged_target=merged_target,
            n_source=n_source,
            source_name=source_key,
            target_name=target_key,
        )
    else:
        target_preset = expand_preset_dict(source_preset, merged=merged_source)

    target_cores_yaml = target_preset["cores"]
    models = _load_models_block(args.config)

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = load_config(args.config)
    full_raw = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    infer_section = full_raw.get("infer") or {}
    source_merged = merged_model_preset_raw(models, source_key)
    source_settings = _parse_model_preset(source_key, source_merged)
    source_infer_tuple = infer_core_loops_from_checkpoint_or_config(
        payload=payload,
        n_cores=n_source,
        preset_loops=resolve_infer_core_loops(infer_section, source_key, source_settings),
    )
    infer_list = list(source_infer_tuple)
    new_payload = expand_checkpoint_payload(
        payload,
        target_preset_name=target_key,
        target_cores_yaml=target_cores_yaml,
        source_n_cores=n_source,
        infer_loops=infer_list,
        cfg=cfg,
        source_preset_name=source_key,
        models_block=models,
        infer_section=infer_section,
    )

    if args.output is not None:
        out_path = args.output.resolve()
    else:
        out_path = ckpt_path.parent / f"last_{target_key}.pt"
    if out_path == ckpt_path:
        raise ValueError(
            f"refusing to overwrite source checkpoint {ckpt_path}; omit --output for last_{target_key}.pt"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new_payload, out_path)
    print(f"saved → {out_path}", flush=True)
    print(
        f"cores: {n_source} → {len(target_cores_yaml)} "
        "(each source core copied once; copied attention and MoE expert output projections zero-initialized)",
        flush=True,
    )
    if new_payload.get("optimizer") is not None:
        print(
            "optimizer: existing states preserved; copied core states zero-initialized; gradients cleared",
            flush=True,
        )

    expanded_infer = tuple(
        _write_infer_core_loops_map(
            args.config,
            source_name=source_key,
            target_name=target_key,
            source_loops=infer_list,
        )
    )
    _verify_load(cfg, args.config, target_key, out_path, expanded_infer)


if __name__ == "__main__":
    main()