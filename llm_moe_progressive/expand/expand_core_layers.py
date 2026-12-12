"""Expand depth inside one recurrent core by duplicating its middle layer (n // 2).

For core ``core_index`` with ``n`` layers (0 .. n-1), let ``mid = n // 2``:
  - Layers ``0 .. mid`` stay in place (weights + AdamW state preserved).
  - Layer ``mid + 1`` copies layer ``mid``, with ``attn.out_proj`` and all MoE expert ``down``
    projections zero-initialized. Its AdamW state also starts at zero.
  - Layers ``mid + 1 .. n - 1`` shift to ``mid + 2 .. n`` (weights + AdamW state preserved).
  - All other cores and non-core parameters are preserved unchanged.

Example (core with 3 layers → 4 layers, mid = 1):
    [L0, L1, L2] → [L0, L1, L1', L2]

    uv run python expand/expand_core_layers.py \\
        --checkpoint training_session/last.pt \\
        --source-preset tiny_2 \\
        --target-preset tiny_2_c0 \\
        --core-index 0 \\
        --write-config
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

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

# Shared helpers live in expand_depth.py (sibling); load without package name clash.
_EXPAND_DEPTH_PATH = Path(__file__).resolve().parent / "expand_depth.py"
_SPEC = importlib.util.spec_from_file_location("_expand_depth_shared", _EXPAND_DEPTH_PATH)
assert _SPEC and _SPEC.loader
_expand_depth = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_expand_depth)
_load_models_block = _expand_depth._load_models_block
_verify_load = _expand_depth._verify_load
_write_infer_core_loops_entry = _expand_depth._write_infer_core_loops_entry
_copy_optimizer_groups = _expand_depth._copy_optimizer_groups
_validate_depth_optimizer_slot = _expand_depth._validate_depth_optimizer_slot
_zero_copied_projection = _expand_depth._zero_copied_projection
_zero_optimizer_slot = _expand_depth._zero_optimizer_slot


def _parse_core_block_param_key(name: str, *, core_index: int) -> tuple[int, str] | None:
    """If ``name`` belongs to ``cores.<core_index>.stack.blocks.<idx>.<suffix>``, return ``(idx, suffix)``."""
    prefix = f"cores.{core_index}.stack.blocks."
    if not name.startswith(prefix):
        return None
    rest = name[len(prefix) :]
    idx_str, _, suffix = rest.partition(".")
    if not idx_str.isdigit() or not suffix:
        return None
    return int(idx_str), suffix


def _map_target_param_to_source(
    target_name: str,
    *,
    core_index: int,
    mid_layer: int,
) -> tuple[str, bool]:
    """Return ``(source_name, is_duplicated_layer)`` for a parameter in the expanded model."""
    parsed = _parse_core_block_param_key(target_name, core_index=core_index)
    if parsed is None:
        return target_name, False
    tgt_idx, suffix = parsed
    prefix = f"cores.{core_index}.stack.blocks."
    if tgt_idx <= mid_layer:
        return target_name, False
    if tgt_idx == mid_layer + 1:
        return f"{prefix}{mid_layer}.{suffix}", True
    return f"{prefix}{tgt_idx - 1}.{suffix}", False


def expand_core_layers_preset_dict(
    preset_yaml: dict[str, Any],
    *,
    merged: dict[str, Any],
    core_index: int,
) -> dict[str, Any]:
    """Return a preset dict with ``cores[core_index].layers`` incremented by 1."""
    cores_raw = merged.get("cores")
    if not isinstance(cores_raw, list) or not cores_raw:
        raise ValueError("source preset must define a non-empty cores list")
    if not (0 <= core_index < len(cores_raw)):
        raise ValueError(f"core_index {core_index} out of range (0..{len(cores_raw) - 1})")
    out = copy.deepcopy(preset_yaml)
    if "n_head" in merged:
        out["n_head"] = int(merged["n_head"])
    out_cores = copy.deepcopy(cores_raw)
    out_cores[core_index]["layers"] = int(out_cores[core_index]["layers"]) + 1
    out["cores"] = out_cores
    return out


def expand_model_state_dict_core_layer(
    state: dict[str, torch.Tensor],
    *,
    core_index: int,
    n_source_layers: int,
) -> dict[str, torch.Tensor]:
    """Duplicate layer ``mid = n_source_layers // 2`` inside ``cores.<core_index>`` at ``mid + 1``.

    Zero the duplicated layer's attention and MoE expert output projections, including biases.
    """
    if n_source_layers < 1:
        raise ValueError(f"core {core_index} must have at least 1 layer, got {n_source_layers}")
    mid = n_source_layers // 2
    prefix = f"cores.{core_index}.stack.blocks."

    out: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        parsed = _parse_core_block_param_key(key, core_index=core_index)
        if parsed is None:
            out[key] = tensor.detach().clone()
            continue
        src_idx, suffix = parsed
        if src_idx >= n_source_layers:
            raise ValueError(
                f"unexpected block index {src_idx} in {key!r} (core {core_index} has {n_source_layers} layers)"
            )
        if src_idx < mid:
            out[f"{prefix}{src_idx}.{suffix}"] = tensor.detach().clone()
        elif src_idx == mid:
            out[f"{prefix}{mid}.{suffix}"] = tensor.detach().clone()
            copy_tensor = torch.zeros_like(tensor) if _zero_copied_projection(suffix) else tensor.detach().clone()
            out[f"{prefix}{mid + 1}.{suffix}"] = copy_tensor
        else:
            out[f"{prefix}{src_idx + 1}.{suffix}"] = tensor.detach().clone()
    return out


def expand_optimizer_and_scaler_core_layer(
    *,
    cfg,
    source_payload: dict[str, Any],
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    core_index: int,
    n_source_layers: int,
    copy_scaler: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Preserve AdamW slots on existing/shifted layers; zero-init slots on the duplicated layer."""
    opt_raw = source_payload.get("optimizer")
    if not isinstance(opt_raw, dict):
        return None, source_payload.get("scaler") if copy_scaler else None

    mid = n_source_layers // 2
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
        src_name, is_copy = _map_target_param_to_source(
            tgt_name,
            core_index=core_index,
            mid_layer=mid,
        )
        try:
            src_param = src_by_name[src_name]
        except KeyError as exc:
            raise KeyError(f"no source param for expanded {tgt_name!r} (expected {src_name!r})") from exc
        slot = opt_src.state.get(src_param)
        if is_copy:
            opt_dst.state[tgt_param] = _zero_optimizer_slot(slot, tgt_param, group_for_param[tgt_param])
        elif slot is not None:
            opt_dst.state[tgt_param] = {
                key: value.clone() if torch.is_tensor(value) else value for key, value in slot.items()
            }

    target_model.zero_grad(set_to_none=True)
    scaler_out = source_payload.get("scaler") if copy_scaler else None
    return opt_dst.state_dict(), scaler_out if isinstance(scaler_out, dict) else None


def _validate_core_layer_expanded(
    *,
    source_state: dict[str, torch.Tensor],
    expanded_state: dict[str, torch.Tensor],
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    source_opt_raw: dict[str, Any] | None,
    target_opt_raw: dict[str, Any] | None,
    core_index: int,
    n_source_layers: int,
    cfg,
) -> None:
    mid = n_source_layers // 2
    zeroed_count = 0
    for tgt_name, tgt_tensor in expanded_state.items():
        src_name, is_copy = _map_target_param_to_source(
            tgt_name,
            core_index=core_index,
            mid_layer=mid,
        )
        src_tensor = source_state[src_name]
        if is_copy and _zero_copied_projection(tgt_name):
            if torch.count_nonzero(tgt_tensor).item() != 0:
                raise ValueError(f"copied projection {tgt_name!r} is not zero-initialized")
            zeroed_count += 1
        elif not torch.equal(tgt_tensor, src_tensor):
            raise ValueError(f"expanded weight {tgt_name!r} does not match source {src_name!r}")
    if zeroed_count == 0:
        raise ValueError(
            f"core {core_index} layer expand did not find any duplicated output projections to zero-initialize"
        )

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
            src_name, is_copy = _map_target_param_to_source(
                tgt_name,
                core_index=core_index,
                mid_layer=mid,
            )
            src_param = src_by_name[src_name]
            _validate_depth_optimizer_slot(
                tgt_name,
                opt_src.state.get(src_param),
                opt_dst.state.get(tgt_param),
                is_copy=is_copy,
            )


def _validate_target_cores_match(
    *,
    source_cores: list[dict[str, Any]],
    target_cores: list[dict[str, Any]],
    core_index: int,
    source_name: str,
    target_name: str,
) -> None:
    if len(target_cores) != len(source_cores):
        raise ValueError(
            f"models.{target_name} has {len(target_cores)} cores; expected {len(source_cores)} (same as {source_name})"
        )
    for idx, (src_c, tgt_c) in enumerate(zip(source_cores, target_cores, strict=True)):
        expected_layers = int(src_c["layers"]) + (1 if idx == core_index else 0)
        if int(tgt_c["layers"]) != expected_layers:
            raise ValueError(
                f"models.{target_name}.cores[{idx}].layers={tgt_c['layers']}; "
                f"expected {expected_layers} (core_index={core_index} from {source_name})"
            )


def _validate_target_width_matches(
    *,
    merged_source: dict[str, Any],
    merged_target: dict[str, Any],
    source_name: str,
    target_name: str,
) -> None:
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
    core_index: int,
) -> dict[str, Any]:
    target_preset = expand_core_layers_preset_dict(
        source_preset_yaml,
        merged=merged_source,
        core_index=core_index,
    )
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    models = raw.setdefault("models", {})
    if target_name in models and target_name != MODEL_DEFAULTS_KEY:
        merged_target = merged_model_preset_raw(models, target_name)
        _validate_target_width_matches(
            merged_source=merged_source,
            merged_target=merged_target,
            source_name=source_name,
            target_name=target_name,
        )
        _validate_target_cores_match(
            source_cores=merged_source["cores"],
            target_cores=merged_target["cores"],
            core_index=core_index,
            source_name=source_name,
            target_name=target_name,
        )
        print(f"config: models.{target_name} already exists — leaving yaml preset unchanged", flush=True)
        return models[target_name]
    models[target_name] = target_preset
    config_path.write_text(yaml.dump(raw, sort_keys=False, default_flow_style=False), encoding="utf-8")
    src_l = int(merged_source["cores"][core_index]["layers"])
    print(
        f"config: added models.{target_name} (core {core_index} layers {src_l} → {src_l + 1} from {source_name})",
        flush=True,
    )
    return target_preset


def expand_checkpoint_payload_core_layer(
    payload: dict[str, Any],
    *,
    target_preset_name: str,
    source_preset_name: str,
    core_index: int,
    models_block: dict[str, Any],
    cfg,
    infer_section: dict[str, Any],
) -> dict[str, Any]:
    model_state_raw = payload["model"]
    if not isinstance(model_state_raw, dict):
        raise TypeError("checkpoint model entry must be a state dict")
    model_state = model_state_dict_for_load(model_state_raw)

    source_merged = merged_model_preset_raw(models_block, source_preset_name)
    target_merged = merged_model_preset_raw(models_block, target_preset_name)
    source_settings = _parse_model_preset(source_preset_name, source_merged)
    target_settings = _parse_model_preset(target_preset_name, target_merged)
    ckpt_n_head = payload.get("n_head")
    if ckpt_n_head is not None and int(ckpt_n_head) != source_settings.n_head:
        raise ValueError(
            f"checkpoint n_head={ckpt_n_head} != source preset {source_preset_name!r} n_head={source_settings.n_head}"
        )
    _validate_target_width_matches(
        merged_source=source_merged,
        merged_target=target_merged,
        source_name=source_preset_name,
        target_name=target_preset_name,
    )

    if not (0 <= core_index < source_settings.n_cores):
        raise ValueError(f"core_index {core_index} out of range (0..{source_settings.n_cores - 1})")
    _validate_target_cores_match(
        source_cores=source_merged["cores"],
        target_cores=target_merged["cores"],
        core_index=core_index,
        source_name=source_preset_name,
        target_name=target_preset_name,
    )

    n_source_layers = source_settings.cores[core_index].layers
    expanded_model = expand_model_state_dict_core_layer(
        model_state,
        core_index=core_index,
        n_source_layers=n_source_layers,
    )

    new_payload = dict(payload)
    new_payload.pop("tie_embeddings", None)
    new_payload["architecture"] = ARCHITECTURE
    new_payload["model_size"] = target_preset_name
    new_payload["model"] = expanded_model
    new_payload["d_model"] = target_settings.d_model
    new_payload["d_ff"] = target_settings.d_ff
    new_payload["n_head"] = target_settings.n_head
    new_payload["prelude"] = payload.get("prelude", {"layers": target_settings.prelude.layers})
    new_payload["coda"] = payload.get("coda", {"layers": target_settings.coda.layers})
    new_payload["cores"] = [
        {
            "layers": c.layers,
            "loops_train": list(c.loops_train),
            **({"num_routers": c.num_routers} if c.num_routers is not None else {}),
        }
        for c in target_settings.cores
    ]
    new_payload["moe"] = asdict(target_settings.moe)

    infer = infer_core_loops_from_checkpoint_or_config(
        payload=payload,
        n_cores=source_settings.n_cores,
        preset_loops=resolve_infer_core_loops(infer_section, source_preset_name, source_settings),
    )
    new_payload["infer_core_loops"] = list(infer)

    source_model = build_model(source_settings, infer_core_loops=infer)
    target_model = build_model(target_settings, infer_core_loops=infer)
    source_model.load_state_dict(model_state, strict=True)
    target_model.load_state_dict(expanded_model, strict=True)

    opt_dict, scaler_dict = expand_optimizer_and_scaler_core_layer(
        cfg=cfg,
        source_payload=payload,
        source_model=source_model,
        target_model=target_model,
        core_index=core_index,
        n_source_layers=n_source_layers,
        copy_scaler=True,
    )
    _validate_core_layer_expanded(
        source_state=model_state,
        expanded_state=expanded_model,
        source_model=source_model,
        target_model=target_model,
        source_opt_raw=payload.get("optimizer") if isinstance(payload.get("optimizer"), dict) else None,
        target_opt_raw=opt_dict,
        core_index=core_index,
        n_source_layers=n_source_layers,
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Duplicate the middle layer (n // 2) inside one recurrent core"
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Source .pt (e.g. training_session/last.pt)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Expanded checkpoint path (default: <checkpoint-dir>/last_<target-preset>.pt)",
    )
    parser.add_argument("--source-preset", required=True, help="Config preset to expand from")
    parser.add_argument("--target-preset", required=True, help="Name for expanded preset")
    parser.add_argument(
        "--core-index",
        type=int,
        required=True,
        help="0-based index of the core whose middle layer (n // 2) will be duplicated",
    )
    parser.add_argument(
        "--write-config",
        action="store_true",
        help="Add models.<target-preset> to config.yaml if missing",
    )
    args = parser.parse_args(argv)

    ckpt_path = args.checkpoint.resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    models = _load_models_block(args.config)
    source_key = args.source_preset.strip().lower()
    target_key = args.target_preset.strip().lower()
    source_preset_yaml = models.get(source_key)
    if not isinstance(source_preset_yaml, dict):
        known = ", ".join(list_model_preset_names(models))
        raise ValueError(f"source preset {source_key!r} not in models ({known})")
    merged_source = merged_model_preset_raw(models, source_key)
    source_cores = merged_source.get("cores")
    if not isinstance(source_cores, list) or not source_cores:
        raise ValueError(f"models.{source_key}.cores must be a non-empty list")
    if not (0 <= args.core_index < len(source_cores)):
        raise ValueError(f"--core-index {args.core_index} out of range (0..{len(source_cores) - 1})")

    if args.write_config or target_key not in models:
        _write_target_preset(
            args.config,
            source_name=source_key,
            target_name=target_key,
            source_preset_yaml=source_preset_yaml,
            merged_source=merged_source,
            core_index=args.core_index,
        )
    else:
        merged_target = merged_model_preset_raw(models, target_key)
        _validate_target_width_matches(
            merged_source=merged_source,
            merged_target=merged_target,
            source_name=source_key,
            target_name=target_key,
        )
        _validate_target_cores_match(
            source_cores=source_cores,
            target_cores=merged_target["cores"],
            core_index=args.core_index,
            source_name=source_key,
            target_name=target_key,
        )

    models = _load_models_block(args.config)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = load_config(args.config)
    infer_section = (yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}).get("infer") or {}

    new_payload = expand_checkpoint_payload_core_layer(
        payload,
        target_preset_name=target_key,
        source_preset_name=source_key,
        core_index=args.core_index,
        models_block=models,
        cfg=cfg,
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
    n_src_layers = int(source_cores[args.core_index]["layers"])
    mid = n_src_layers // 2
    print(f"saved → {out_path}", flush=True)
    print(
        f"core {args.core_index}: layers {n_src_layers} → {n_src_layers + 1} "
        f"(duplicated layer {mid} → {mid + 1}; copied attention and MoE expert output projections zero-initialized)",
        flush=True,
    )
    if new_payload.get("optimizer") is not None:
        print(
            "optimizer: existing states preserved; duplicated layer states zero-initialized; gradients cleared",
            flush=True,
        )

    source_settings = _parse_model_preset(source_key, merged_source)
    infer = infer_core_loops_from_checkpoint_or_config(
        payload=payload,
        n_cores=source_settings.n_cores,
        preset_loops=resolve_infer_core_loops(infer_section, source_key, source_settings),
    )
    target_infer = tuple(
        _write_infer_core_loops_entry(
            args.config,
            source_name=source_key,
            target_name=target_key,
            source_loops=list(infer),
            target_loops=list(infer),
        )
    )
    _verify_load(cfg, args.config, target_key, out_path, target_infer)


if __name__ == "__main__":
    main()
