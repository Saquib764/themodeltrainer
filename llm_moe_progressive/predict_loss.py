"""Predict final cross-entropy from Chinchilla-style scaling laws (N params, D train tokens).

    uv run python predict_loss.py
    uv run llm-moe predict-loss

Coefficients are the widely used Hoffmann et al. (2022) fit:

    L(N, D) = E + A / N^α + B / D^β

with N = trainable parameters, D = tokens seen over train.steps (not dataset size alone).
Predictions are rough order-of-magnitude guides, not guarantees for TinyStories / Parcae.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from config import (
    CONFIG_PATH,
    Config,
    _parse_model_preset,
    list_model_preset_names,
    load_config,
    merged_model_preset_raw,
)
from model import build_model

# Hoffmann et al. (Chinchilla), approximate joint law in nats (natural-log CE).
_CHINCHILLA_E = 1.69
_CHINCHILLA_A = 406.4
_CHINCHILLA_B = 410.7
_CHINCHILLA_ALPHA = 0.34
_CHINCHILLA_BETA = 0.28


@dataclass(frozen=True)
class LossPrediction:
    name: str
    params: int
    embed: int
    transformer: int
    head: int
    seq_len: int
    train_tokens: int
    loss_nats: float
    loss_model_term: float
    loss_data_term: float
    perplexity: float


def _infer_loops_for_preset(model_settings) -> tuple[int, ...]:
    return tuple((lo + hi) // 2 for lo, hi in (c.loops_train for c in model_settings.cores))


def training_tokens_seen(*, steps: int, batch_size: int, grad_accum: int, seq_len: int) -> int:
    return steps * batch_size * grad_accum * seq_len


def chinchilla_loss(n_params: int, n_tokens: int) -> float:
    if n_params < 1 or n_tokens < 1:
        raise ValueError("n_params and n_tokens must be >= 1")
    return (
        _CHINCHILLA_E
        + _CHINCHILLA_A / (n_params**_CHINCHILLA_ALPHA)
        + _CHINCHILLA_B / (n_tokens**_CHINCHILLA_BETA)
    )


def chinchilla_model_term(n_params: int) -> float:
    return _CHINCHILLA_E + _CHINCHILLA_A / (n_params**_CHINCHILLA_ALPHA)


def chinchilla_data_term(n_tokens: int) -> float:
    return _CHINCHILLA_E + _CHINCHILLA_B / (n_tokens**_CHINCHILLA_BETA)


def predict_for_preset(
    name: str,
    preset_raw: dict[str, Any],
    *,
    cfg: Config,
) -> LossPrediction:
    settings = _parse_model_preset(name, preset_raw)
    infer_loops = _infer_loops_for_preset(settings)
    model = build_model(settings, infer_core_loops=infer_loops)
    params = model.count_parameters()
    embed, transformer, head = model.count_parameters_breakdown()
    d_tokens = training_tokens_seen(
        steps=cfg.train.steps,
        batch_size=cfg.train.batch_size,
        grad_accum=cfg.train.gradient_accumulation,
        seq_len=settings.seq_len,
    )
    loss = chinchilla_loss(params, d_tokens)
    return LossPrediction(
        name=name,
        params=params,
        embed=embed,
        transformer=transformer,
        head=head,
        seq_len=settings.seq_len,
        train_tokens=d_tokens,
        loss_nats=loss,
        loss_model_term=chinchilla_model_term(params),
        loss_data_term=chinchilla_data_term(d_tokens),
        perplexity=math.exp(loss),
    )


def _fmt_int(n: int) -> str:
    return f"{n:,}"


def run(cfg: Config, *, config_path: Path, model_names: tuple[str, ...] | None = None) -> list[LossPrediction]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    models = raw.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError(f"{config_path}: models section missing or empty")
    names = sorted(model_names if model_names else list_model_preset_names(models))
    active = cfg.model.name

    print("=== Scaling loss prediction (Chinchilla) ===", flush=True)
    print(f"config: {config_path.resolve()}", flush=True)
    print(f"active model in yaml: {active}", flush=True)
    print(
        f"train budget: steps={cfg.train.steps:,}  batch={cfg.train.batch_size}  "
        f"accum={cfg.train.gradient_accumulation}",
        flush=True,
    )
    print(
        f"law: L = {_CHINCHILLA_E} + {_CHINCHILLA_A}/N^{_CHINCHILLA_ALPHA} "
        f"+ {_CHINCHILLA_B}/D^{_CHINCHILLA_BETA}  (N params, D train tokens, nats)",
        flush=True,
    )
    print("Note: fit is from large-scale LM pretraining; use as relative comparison between presets.\n", flush=True)

    try:
        from data import estimate_train_capacity

        cap = estimate_train_capacity(cfg)
        print(
            f"dataset (est.): ~{_fmt_int(cap.est_tokens)} tokens in train split  "
            f"({cap.stories:,} stories, ~{cap.mean_tokens_per_story:.1f} tok/story)\n",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001 — log and continue
        print(f"dataset: could not estimate train capacity ({exc})\n", flush=True)

    results: list[LossPrediction] = []
    for name in names:
        if name not in models:
            raise ValueError(f"model {name!r} not in config models")
        pred = predict_for_preset(name, merged_model_preset_raw(models, name), cfg=cfg)
        results.append(pred)
        steps_per_token = pred.train_tokens / max(cfg.train.steps, 1)
        print(f"--- {name} {'(active)' if name == active else ''} ---", flush=True)
        print(f"  params:       {_fmt_int(pred.params)}  (embed {_fmt_int(pred.embed)}, ", end="", flush=True)
        print(f"transformer {_fmt_int(pred.transformer)}, head {_fmt_int(pred.head)})", flush=True)
        print(f"  seq_len:      {pred.seq_len}", flush=True)
        print(
            f"  train tokens: D = {_fmt_int(pred.train_tokens)}  "
            f"(steps × batch × accum × seq_len = {steps_per_token:.0f} tok/step)",
            flush=True,
        )
        print(
            f"  terms (nats): model-only≈{pred.loss_model_term:.4f}  "
            f"data-only≈{pred.loss_data_term:.4f}  combined L≈{pred.loss_nats:.4f}",
            flush=True,
        )
        print(f"  perplexity:   exp(L) ≈ {pred.perplexity:.2f}", flush=True)
        print(flush=True)

    print("=== Summary ===", flush=True)
    header = f"{'model':<12} {'params':>14} {'D_tokens':>14} {'L_nats':>8} {'ppl':>10}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for p in results:
        mark = "*" if p.name == active else " "
        print(
            f"{p.name:<11}{mark} {p.params:>14,} {p.train_tokens:>14,} "
            f"{p.loss_nats:>8.4f} {p.perplexity:>10.2f}",
            flush=True,
        )
    best = min(results, key=lambda r: r.loss_nats)
    print(f"\nLowest predicted L among presets: {best.name} ({best.loss_nats:.4f} nats, ppl {best.perplexity:.2f})", flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict final loss from scaling laws for all model presets")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Subset of preset names (default: every entry under models:)",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    run(cfg, config_path=args.config, model_names=tuple(args.models) if args.models else None)


if __name__ == "__main__":
    main()