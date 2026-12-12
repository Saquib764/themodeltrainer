"""Double d_model and n_head; double d_ff only for dense FFNs.

Embed / lm_head: concat(weight, weight) along the hidden dimension.
qkv: block-diagonal repeat per Wq, Wk, Wv (fused stack), then re-stack.
MoE up/gate and router: duplicate input columns and scale by 1/2.
MoE down: duplicate output rows. Other matrices: block-diagonal duplicate.

    uv run python expand/expand_width.py \\
        --checkpoint training_session_1/last.pt \\
        --source-preset tiny_1 \\
        --target-preset tiny_1_2x \\
        --write-config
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
    ModelSettings,
    _parse_model_preset,
    _parse_moe_settings,
    infer_core_loops_from_checkpoint_or_config,
    list_model_preset_names,
    load_config,
    merged_model_preset_raw,
    resolve_infer_core_loops,
)
from model import ARCHITECTURE, build_model, model_state_dict_for_load
from train import _param_groups

if __package__:
    from .expand_depth import _load_models_block, _verify_load, _write_infer_core_loops_entry
else:
    from expand_depth import _load_models_block, _verify_load, _write_infer_core_loops_entry


def repeat_width_1d(t: torch.Tensor) -> torch.Tensor:
    return torch.cat([t, t], dim=0)


def repeat_vocab_row_width(t: torch.Tensor) -> torch.Tensor:
    """Embedding / lm_head weights [vocab_size, d_model] → duplicate hidden dim."""
    return torch.cat([t, t], dim=1)


def block_repeat_width_2d(w: torch.Tensor) -> torch.Tensor:
    """Linear weight [out, in] → block-diagonal [2·out, 2·in] with w on both blocks."""
    o, i = w.shape
    z = torch.zeros(o, i, dtype=w.dtype, device=w.device)
    top = torch.cat([w, z], dim=1)
    bottom = torch.cat([z, w], dim=1)
    return torch.cat([top, bottom], dim=0)


def expand_qkv_weight(w: torch.Tensor, *, source_d_model: int) -> torch.Tensor:
    """Fused qkv [3·d, d] as stacked Wq/Wk/Wv — block-repeat each projection, then re-stack."""
    d = source_d_model
    expected = (3 * d, d)
    if tuple(w.shape) != expected:
        raise ValueError(f"qkv.weight: expected {expected}, got {tuple(w.shape)}")
    parts = w.split(d, dim=0)
    return torch.cat([block_repeat_width_2d(part) for part in parts], dim=0)


def expand_qkv_bias(b: torch.Tensor, *, source_d_model: int) -> torch.Tensor:
    """Fused qkv bias [3·d] as stacked bq/bk/bv — repeat each projection bias, then re-stack."""
    d = source_d_model
    expected = (3 * d,)
    if tuple(b.shape) != expected:
        raise ValueError(f"qkv.bias: expected {expected}, got {tuple(b.shape)}")
    parts = b.split(d, dim=0)
    return torch.cat([repeat_width_1d(part) for part in parts], dim=0)


def is_vocab_hidden_weight(param_key: str) -> bool:
    """embed and lm_head store weights as [vocab_size, d_model]."""
    return param_key in ("embed.weight", "lm_head.weight")


def is_qkv_weight(param_key: str) -> bool:
    return param_key.endswith(".qkv.weight")


def _moe_projection(param_key: str) -> str | None:
    parts = param_key.split(".")
    if len(parts) >= 5 and parts[-5:-3] == ["mlp", "experts"] and parts[-3].isdigit():
        return parts[-2]
    if len(parts) >= 4 and parts[-4:-2] == ["mlp", "routers"] and parts[-2].isdigit():
        return "router"
    return None


def is_qkv_bias(param_key: str) -> bool:
    return param_key.endswith(".qkv.bias")


def expand_parameter_tensor(
    param_key: str,
    t: torch.Tensor,
    *,
    vocab_size: int,
    source_d_model: int,
) -> torch.Tensor:
    projection = _moe_projection(param_key)
    if t.ndim == 1:
        # Up/gate/router output channels do not change; down bias follows its output rows.
        if projection in ("up", "gate", "router"):
            return t.clone()
        if is_qkv_bias(param_key):
            return expand_qkv_bias(t, source_d_model=source_d_model)
        return repeat_width_1d(t)
    if t.ndim == 2:
        if projection in ("up", "gate", "router"):
            return torch.cat([t, t], dim=1) * 0.5
        if projection == "down":
            return torch.cat([t, t], dim=0)
        if is_vocab_hidden_weight(param_key):
            if t.shape[0] != vocab_size:
                raise ValueError(f"{param_key}: expected vocab dim {vocab_size}, got {t.shape[0]}")
            return repeat_vocab_row_width(t)
        if is_qkv_weight(param_key):
            return expand_qkv_weight(t, source_d_model=source_d_model)
        return block_repeat_width_2d(t)
    raise ValueError(f"cannot expand width for {param_key!r} with shape {tuple(t.shape)}")


def expand_model_state_dict(
    state: dict[str, torch.Tensor],
    *,
    vocab_size: int,
    source_d_model: int,
) -> dict[str, torch.Tensor]:
    return {
        key: expand_parameter_tensor(
            key,
            tensor.detach().clone(),
            vocab_size=vocab_size,
            source_d_model=source_d_model,
        )
        for key, tensor in state.items()
    }


def _expanded_d_ff(d_ff: int, *, use_moe: bool) -> int:
    return d_ff if use_moe else 2 * d_ff


def _validate_width_target(source: ModelSettings, target: ModelSettings) -> None:
    expected = {
        "d_model": 2 * source.d_model,
        "d_ff": _expanded_d_ff(source.d_ff, use_moe=source.moe.enabled),
        "n_head": 2 * source.n_head,
    }
    for field, value in expected.items():
        actual = getattr(target, field)
        if actual != value:
            rule = "unchanged per-expert width" if field == "d_ff" and source.moe.enabled else "2× source"
            raise ValueError(f"models.{target.name}.{field}={actual}; expected {value} ({rule})")


def expand_width_preset_dict(preset_yaml: dict[str, Any], *, merged: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(preset_yaml)
    moe = _parse_moe_settings(merged.get("moe"), label="source")
    out["d_model"] = 2 * int(merged["d_model"])
    out["d_ff"] = _expanded_d_ff(int(merged["d_ff"]), use_moe=moe.enabled)
    out["n_head"] = 2 * int(merged["n_head"])
    return out


def _validate_lm_head_expanded(
    *,
    model_state: dict[str, torch.Tensor],
    expanded_state: dict[str, torch.Tensor],
    source_d_model: int,
    target_d_model: int,
) -> None:
    if "lm_head.weight" not in model_state:
        raise ValueError("source checkpoint missing lm_head.weight (legacy tied ckpt should be migrated first)")
    if "lm_head.weight" not in expanded_state:
        raise ValueError("expanded checkpoint missing lm_head.weight")
    emb = expanded_state["embed.weight"]
    head = expanded_state["lm_head.weight"]
    if emb.shape != head.shape:
        raise ValueError(f"embed.shape {tuple(emb.shape)} != lm_head.shape {tuple(head.shape)}")
    if emb.shape[1] != target_d_model:
        raise ValueError(f"expected hidden dim {target_d_model}, embed has {emb.shape[1]}")
    src_head = model_state["lm_head.weight"]
    for part, slc in (("left", slice(None, source_d_model)), ("right", slice(source_d_model, None))):
        if not torch.allclose(head[:, slc], src_head):
            raise ValueError(f"lm_head width expand did not copy source weights on {part} block")
        if not torch.allclose(emb[:, slc], model_state["embed.weight"]):
            raise ValueError(f"embed width expand did not copy source weights on {part} block")


def _write_target_preset(
    config_path: Path,
    *,
    source_name: str,
    target_name: str,
    source_preset_yaml: dict[str, Any],
    merged_source: dict[str, Any],
) -> dict[str, Any]:
    target_preset = expand_width_preset_dict(source_preset_yaml, merged=merged_source)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    models = raw.setdefault("models", {})
    if target_name in models and target_name != MODEL_DEFAULTS_KEY:
        _validate_width_target(
            _parse_model_preset(source_name, merged_source),
            _parse_model_preset(target_name, merged_model_preset_raw(models, target_name)),
        )
        print(f"config: models.{target_name} already exists — leaving yaml preset unchanged", flush=True)
        return models[target_name]
    else:
        models[target_name] = target_preset
        config_path.write_text(yaml.dump(raw, sort_keys=False, default_flow_style=False), encoding="utf-8")
        print(
            f"config: added models.{target_name} (d_model×2, n_head×2, d_ff={target_preset['d_ff']} from {source_name})",
            flush=True,
        )
    return target_preset


def expand_optimizer_width(
    *,
    cfg,
    source_payload: dict[str, Any],
    source_model: torch.nn.Module,
    target_model: torch.nn.Module,
    vocab_size: int,
    source_d_model: int,
) -> dict[str, Any] | None:
    opt_raw = source_payload.get("optimizer")
    if not isinstance(opt_raw, dict):
        return None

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

    src_by_name = dict(source_model.named_parameters())
    for tgt_name, tgt_param in target_model.named_parameters():
        src_param = src_by_name[tgt_name]
        slot = opt_src.state.get(src_param)
        if slot is None:
            continue
        new_slot: dict[str, Any] = {}
        for key, value in slot.items():
            if torch.is_tensor(value) and value.shape == src_param.shape:
                new_slot[key] = expand_parameter_tensor(
                    tgt_name,
                    value,
                    vocab_size=vocab_size,
                    source_d_model=source_d_model,
                )
            else:
                new_slot[key] = value.clone() if torch.is_tensor(value) else value
        opt_dst.state[tgt_param] = new_slot

    for g_dst, g_src in zip(opt_dst.param_groups, opt_src.param_groups):
        for key, value in g_src.items():
            if key != "params":
                g_dst[key] = value

    target_model.zero_grad(set_to_none=True)
    return opt_dst.state_dict()


def expand_checkpoint_payload_width(
    payload: dict[str, Any],
    *,
    target_preset_name: str,
    source_preset_name: str,
    models_block: dict[str, Any],
    cfg,
    infer_section: dict[str, Any],
) -> dict[str, Any]:
    model_state_raw = payload["model"]
    if not isinstance(model_state_raw, dict):
        raise TypeError("checkpoint model entry must be a state dict")
    model_state = model_state_dict_for_load(model_state_raw)

    target_merged = merged_model_preset_raw(models_block, target_preset_name)
    source_merged = merged_model_preset_raw(models_block, source_preset_name)
    target_settings = _parse_model_preset(target_preset_name, target_merged)
    source_settings = _parse_model_preset(source_preset_name, source_merged)

    ckpt_n_head = payload.get("n_head")
    if ckpt_n_head is not None and int(ckpt_n_head) != source_settings.n_head:
        raise ValueError(
            f"checkpoint n_head={ckpt_n_head} != source preset {source_preset_name!r} n_head={source_settings.n_head}"
        )
    _validate_width_target(source_settings, target_settings)
    if source_settings.d_model % source_settings.n_head != 0:
        raise ValueError("source d_model must divide n_head")
    src_head_dim = source_settings.d_model // source_settings.n_head
    tgt_head_dim = target_settings.d_model // target_settings.n_head
    if src_head_dim != tgt_head_dim:
        raise ValueError(
            f"head_dim must be preserved across width expand ({src_head_dim} vs {tgt_head_dim})"
        )

    vocab_size = target_settings.vocab_size
    expanded_model = expand_model_state_dict(
        model_state,
        vocab_size=vocab_size,
        source_d_model=source_settings.d_model,
    )
    _validate_lm_head_expanded(
        model_state=model_state,
        expanded_state=expanded_model,
        source_d_model=source_settings.d_model,
        target_d_model=target_settings.d_model,
    )

    new_payload = dict(payload)
    new_payload.pop("tie_embeddings", None)
    new_payload["architecture"] = ARCHITECTURE
    new_payload["model_size"] = target_preset_name
    new_payload["model"] = expanded_model
    new_payload["d_model"] = target_settings.d_model
    new_payload["d_ff"] = target_settings.d_ff
    new_payload["n_head"] = target_settings.n_head
    new_payload["moe"] = asdict(target_settings.moe)

    n_cores = len(source_settings.cores)
    infer = infer_core_loops_from_checkpoint_or_config(
        payload=payload,
        n_cores=n_cores,
        preset_loops=resolve_infer_core_loops(infer_section, source_preset_name, source_settings),
    )
    new_payload["infer_core_loops"] = list(infer)

    source_model = build_model(source_settings, infer_core_loops=infer)
    target_model = build_model(target_settings, infer_core_loops=infer)
    source_model.load_state_dict(model_state, strict=True)
    target_model.load_state_dict(expanded_model, strict=True)

    opt_dict = expand_optimizer_width(
        cfg=cfg,
        source_payload=payload,
        source_model=source_model,
        target_model=target_model,
        vocab_size=vocab_size,
        source_d_model=source_settings.d_model,
    )
    if opt_dict is not None:
        new_payload["optimizer"] = opt_dict
    else:
        new_payload.pop("optimizer", None)
    if isinstance(payload.get("scaler"), dict):
        new_payload["scaler"] = payload["scaler"]
    else:
        new_payload.pop("scaler", None)

    return new_payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Double d_model and n_head (double d_ff for dense presets only)"
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="Default: <checkpoint-dir>/last_<target>.pt")
    parser.add_argument("--source-preset", required=True)
    parser.add_argument("--target-preset", required=True)
    parser.add_argument("--write-config", action="store_true")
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

    if args.write_config or target_key not in models:
        _write_target_preset(
            args.config,
            source_name=source_key,
            target_name=target_key,
            source_preset_yaml=source_preset_yaml,
            merged_source=merged_source,
        )
    models = _load_models_block(args.config)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = load_config(args.config)
    infer_section = yaml.safe_load(args.config.read_text(encoding="utf-8")).get("infer") or {}

    new_payload = expand_checkpoint_payload_width(
        payload,
        target_preset_name=target_key,
        source_preset_name=source_key,
        models_block=models,
        cfg=cfg,
        infer_section=infer_section,
    )

    if args.output is not None:
        out_path = args.output.resolve()
    else:
        out_path = ckpt_path.parent / f"last_{target_key}.pt"
    if out_path == ckpt_path:
        raise ValueError(f"refusing to overwrite source checkpoint {ckpt_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new_payload, out_path)
    print(f"saved → {out_path}", flush=True)
    merged_target = merged_model_preset_raw(models, target_key)
    print(
        f"width: d_model {merged_source['d_model']} → {merged_target['d_model']}  "
        f"d_ff {merged_source['d_ff']} → {merged_target['d_ff']}  "
        f"n_head {merged_source['n_head']} → {merged_target['n_head']}",
        flush=True,
    )
    hw = new_payload["model"]["lm_head.weight"].shape
    print(f"lm_head: copied → {tuple(hw)}", flush=True)
    if new_payload.get("optimizer") is not None:
        print("optimizer: copied (moments expanded with weights, gradients cleared)", flush=True)

    infer_section = (yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}).get("infer") or {}
    source_settings = _parse_model_preset(source_key, merged_source)
    n_cores = len(source_settings.cores)
    infer = infer_core_loops_from_checkpoint_or_config(
        payload=payload,
        n_cores=n_cores,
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