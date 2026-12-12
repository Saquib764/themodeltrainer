"""Continue a prompt from a trained checkpoint.

Run from this folder:

    uv run python infer.py
    uv run python infer.py "Lily had a blue ball"
    uv run python infer.py --prompt "Lily had a blue ball" --tokens 64
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

from config import CONFIG_PATH, Config, load_config, load_dotenv
from data import load_tokenizer, pick_device
from model import build_model, model_state_dict_for_load, validate_checkpoint_arch

CHECKPOINT_NAME = "last.pt"


def _checkpoint_path(path: Path) -> Path:
    if path.is_dir():
        return path / CHECKPOINT_NAME
    return path


@torch.no_grad()
def run(
    cfg: Config,
    *,
    prompt: str | None = None,
    source: Path | None = None,
    max_new_tokens: int | None = None,
) -> str:
    load_dotenv(Path(__file__).resolve().parent)
    text = (prompt if prompt is not None else cfg.infer.prompt).strip()
    if not text:
        raise ValueError("prompt must not be empty")
    n_tokens = cfg.infer.max_new_tokens if max_new_tokens is None else max_new_tokens
    if n_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")

    path = _checkpoint_path(source or cfg.infer.source_model)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")

    device = pick_device()
    state = torch.load(path, map_location="cpu", weights_only=False)
    validate_checkpoint_arch(state, cfg)
    model = build_model(cfg.model, infer_core_loops=cfg.infer.core_loops)
    model.load_state_dict(model_state_dict_for_load(state["model"]))
    model.to(device)
    model.eval()

    tok = load_tokenizer(cfg.data.tokenizer, model_max_length=cfg.data.tokenizer_model_max_length)
    torch.manual_seed(cfg.infer.seed)
    ids = tok.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"prompt {text!r} encoded to zero tokens")
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        n_tokens,
        temperature=cfg.infer.temperature,
        top_k=cfg.infer.top_k,
        stop_id=tok.eos_token_id,
    )
    continuation = tok.decode(out[0].tolist(), skip_special_tokens=False)
    print(continuation, flush=True)
    print(f"checkpoint → {path.resolve()}", flush=True)
    return continuation


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Continue a starting string from a checkpoint")
    parser.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help='Starting text (default: infer.prompt, "Once upon a time")',
    )
    parser.add_argument("--prompt", dest="prompt_flag", default=None, help="Starting text; overrides the positional prompt")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--source", type=Path, default=None, help="Checkpoint file or session folder")
    parser.add_argument("--tokens", type=int, default=None, help="Max new tokens (default: infer.max_new_tokens)")
    args = parser.parse_args(argv)
    prompt = args.prompt_flag if args.prompt_flag is not None else args.prompt
    run(
        load_config(args.config),
        prompt=prompt,
        source=args.source,
        max_new_tokens=args.tokens,
    )


if __name__ == "__main__":
    main()
