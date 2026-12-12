"""CLI: uv run llm-moe train|preview|test|infer."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
from dataclasses import replace
from pathlib import Path

from config import CONFIG_PATH, load_config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TinyStories LM (progressive MoE scaffold)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train on packed TinyStories tokens")
    p_train.add_argument("--config", type=Path, default=CONFIG_PATH)
    p_train.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Prior session last.pt or session folder — weights only, step 0",
    )

    sub.add_parser("preview", help="Print architecture tree and sample batches").add_argument(
        "--config", type=Path, default=CONFIG_PATH
    )
    p_test = sub.add_parser("test", help="Validation loss and generation from checkpoint")
    p_test.add_argument("--config", type=Path, default=CONFIG_PATH)
    p_test.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Checkpoint file or session folder (default: infer.source_model)",
    )

    p_infer = sub.add_parser("infer", help="Continue a starting string from a checkpoint")
    p_infer.add_argument("--config", type=Path, default=CONFIG_PATH)
    p_infer.add_argument(
        "--prompt",
        default=None,
        help='Starting text to continue (default: infer.prompt, "Once upon a time")',
    )
    p_infer.add_argument("--source", type=Path, default=None, help="Checkpoint file or session folder")
    p_infer.add_argument("--tokens", type=int, default=None, help="Max new tokens (default: infer.max_new_tokens)")

    sub.add_parser("predict-loss", help="Chinchilla scaling-law loss estimate for all model presets").add_argument(
        "--config", type=Path, default=CONFIG_PATH
    )

    args = parser.parse_args(argv)
    if args.cmd == "train":
        from train import run as run_train

        cfg = load_config(args.config)
        if args.init_checkpoint is not None:
            train = replace(cfg.train, init_checkpoint=args.init_checkpoint, resume=False)
            cfg = replace(cfg, train=train)
        run_train(cfg)
        return
    if args.cmd == "preview":
        from preview import run as run_preview

        run_preview(load_config(args.config))
        return
    if args.cmd == "infer":
        from infer import run as run_infer

        run_infer(
            load_config(args.config),
            prompt=args.prompt,
            source=args.source,
            max_new_tokens=args.tokens,
        )
        return
    if args.cmd == "predict-loss":
        from predict_loss import run as run_predict_loss

        cfg = load_config(args.config)
        run_predict_loss(cfg, config_path=args.config)
        return
    from test import run as run_test

    run_test(load_config(args.config), source=args.source)


if __name__ == "__main__":
    main()