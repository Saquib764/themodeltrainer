"""Evaluate validation loss and run text generation from a checkpoint."""

from __future__ import annotations

import math
import os
import re
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from tqdm.auto import tqdm

from config import Config, load_config, load_dotenv
from data import build_val_loader, load_tokenizer, log, pick_device
from infer import _checkpoint_path
from model import build_model, model_state_dict_for_load, validate_checkpoint_arch


_RUN_FILE_RE = re.compile(r"^run-(\d+)\.txt$")


def _next_run_path(out_dir: Path) -> Path:
    highest = 0
    if out_dir.is_dir():
        for entry in out_dir.iterdir():
            match = _RUN_FILE_RE.match(entry.name)
            if match is not None:
                highest = max(highest, int(match.group(1)))
    return out_dir / f"run-{highest + 1:03d}.txt"


@torch.no_grad()
def run(cfg: Config, *, source: Path | None = None) -> None:
    load_dotenv(Path(__file__).resolve().parent)
    path = _checkpoint_path(source or cfg.infer.source_model)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")

    device = pick_device()
    log(f"loading checkpoint ← {path.resolve()}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    validate_checkpoint_arch(state, cfg)
    ckpt_step = state.get("step")
    step_str = f"  step {ckpt_step}" if ckpt_step is not None else ""
    model = build_model(cfg.model, infer_core_loops=cfg.infer.core_loops)
    model.load_state_dict(model_state_dict_for_load(state["model"]))
    model.to(device)
    model.eval()
    log(
        f"model: {cfg.model.name} ({model.count_parameters():,} params)  "
        f"device {device}  core_loops {list(cfg.infer.core_loops)}{step_str}"
    )

    log(f"preparing validation loader (split {cfg.data.val_split!r}, batch_size {cfg.train.batch_size}) …")
    val_loader = build_val_loader(cfg)
    tok = load_tokenizer(cfg.data.tokenizer, model_max_length=cfg.data.tokenizer_model_max_length)

    log(f"evaluating up to {cfg.test.batches} validation batches …")
    eval_start = time.perf_counter()
    total = 0.0
    n = 0
    with tqdm(total=cfg.test.batches, desc="eval", unit="batch", dynamic_ncols=True) as pbar:
        for batch_index, (x, y) in enumerate(val_loader):
            if batch_index >= cfg.test.batches:
                break
            x = x.to(device)
            y = y.to(device)
            _, loss = model(x, y)
            total += float(loss)
            n += 1
            running_avg = total / n
            running_ppl = math.exp(min(running_avg, 20))
            pbar.update(1)
            pbar.set_postfix_str(f"loss {running_avg:.4f}  ppl {running_ppl:.2f}")
    eval_sec = time.perf_counter() - eval_start
    avg = total / max(n, 1)
    ppl = math.exp(min(avg, 20))
    log(f"eval done: {n} batches  loss {avg:.4f}  ppl {ppl:.2f}  ({eval_sec:.1f}s)")

    torch.manual_seed(cfg.infer.seed)
    prompt = cfg.infer.prompt
    ids = tok.encode(prompt, add_special_tokens=False)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    log(
        f"generating sample (max_new_tokens={cfg.infer.max_new_tokens}, "
        f"temp={cfg.infer.temperature}, top_k={cfg.infer.top_k}, seed={cfg.infer.seed}) …"
    )
    gen_start = time.perf_counter()
    with tqdm(total=cfg.infer.max_new_tokens, desc="generate", unit="tok", dynamic_ncols=True) as gbar:
        out = model.generate(
            idx,
            cfg.infer.max_new_tokens,
            temperature=cfg.infer.temperature,
            top_k=cfg.infer.top_k,
            stop_id=tok.eos_token_id,
            on_token=lambda _tok_id: gbar.update(1),
        )
    gen_sec = time.perf_counter() - gen_start
    n_gen = out.shape[1] - idx.shape[1]
    hit_eos = tok.eos_token_id is not None and n_gen > 0 and int(out[0, -1].item()) == tok.eos_token_id
    eos_note = " (hit eos)" if hit_eos else ""
    log(f"generated {n_gen} tokens{eos_note}  ({gen_sec:.1f}s)")
    text = tok.decode(out[0].tolist(), skip_special_tokens=False)

    out_dir = cfg.train.session_dir / "test"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = _next_run_path(out_dir)
    config_lines = [
        "### config",
        f"checkpoint: {path}",
        f"model: {cfg.model.name}",
    ]
    if ckpt_step is not None:
        config_lines.append(f"step: {ckpt_step}")
    config_lines.extend(
        [
            f"core_loops: {list(cfg.infer.core_loops)}",
            f"batches: {n}",
            f"temperature: {cfg.infer.temperature}",
            f"top_k: {cfg.infer.top_k}",
            f"max_new_tokens: {cfg.infer.max_new_tokens}",
            f"seed: {cfg.infer.seed}",
        ]
    )
    results_lines = [
        "### results",
        f"loss: {avg:.6f}",
        f"perplexity: {ppl:.4f}",
    ]
    sample_lines = [
        "### sample",
        f"prompt: {prompt!r}",
        text,
    ]
    body = "\n\n".join(
        [
            "\n".join(config_lines),
            "\n".join(results_lines),
            "\n".join(sample_lines),
        ]
    )
    result_path.write_text(body + "\n", encoding="utf-8")
    log(f"eval loss {avg:.4f}  ppl {ppl:.2f}")
    log(f"saved → {result_path.resolve()}")


if __name__ == "__main__":
    run(load_config())
