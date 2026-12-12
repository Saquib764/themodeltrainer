"""Train tiny tied-embedding LM on packed TinyStories tokens."""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from torch.optim import AdamW
from tqdm.auto import tqdm

from config import Config, load_config, load_dotenv
from data import (
    build_train_loader,
    build_val_loader,
    estimate_train_capacity,
    load_tokenizer,
    log,
    log_train_capacity,
    pick_device,
)
from model import ARCHITECTURE, build_model, model_state_dict_for_load, validate_checkpoint_arch

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

CHECKPOINT_NAME = "last.pt"


def _checkpoint_path(path: Path) -> Path:
    if path.is_dir():
        return path / CHECKPOINT_NAME
    return path


def _load_training_state(path: Path) -> dict:
    resolved = _checkpoint_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"checkpoint not found: {resolved}")
    return torch.load(resolved, map_location="cpu", weights_only=False)


def _lr_at_step(cfg: Config, step: int) -> float:
    t = cfg.train
    if t.lr_schedule == "constant":
        return t.learning_rate
    if step < t.warmup_steps:
        return t.learning_rate * (step + 1) / max(t.warmup_steps, 1)
    progress = (step - t.warmup_steps) / max(t.steps - t.warmup_steps, 1)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return t.min_learning_rate + (t.learning_rate - t.min_learning_rate) * cosine


def _param_groups(model: torch.nn.Module, cfg: Config) -> list[dict]:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if not cfg.train.decay_embeddings and ("embed" in name or name.endswith("bias")):
            no_decay.append(param)
        elif param.ndim < 2:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": cfg.train.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _save_checkpoint(
    path: Path,
    *,
    cfg: Config,
    model: torch.nn.Module,
    optimizer: AdamW,
    scaler: torch.amp.GradScaler | None,
    step: int,
) -> None:
    m = cfg.model
    payload: dict[str, object] = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "architecture": ARCHITECTURE,
        "model_size": m.name,
        "vocab_size": m.vocab_size,
        "d_model": m.d_model,
        "prelude": {"layers": m.prelude.layers},
        "cores": [
            {
                "layers": c.layers,
                "loops_train": [c.loops_train[0], c.loops_train[1]],
                **({"num_routers": c.num_routers} if c.num_routers is not None else {}),
            }
            for c in m.cores
        ],
        "moe": {
            "num_experts": m.moe.num_experts,
            "top_k": m.moe.top_k,
            "num_routers": m.moe.num_routers,
            "aux_loss_coef": m.moe.aux_loss_coef,
        },
        "coda": {"layers": m.coda.layers},
        "infer_core_loops": list(model.infer_core_loops),
        "n_head": m.n_head,
        "d_ff": m.d_ff,
        "seq_len": m.seq_len,
        "bias": m.bias,
        "dropout": m.dropout,
        "norm": m.norm,
        "pos_encoding": m.pos_encoding,
        "rope_theta": m.rope_theta,
        "init_std": m.init_std,
    }
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    torch.save(payload, path)


@torch.no_grad()
def _eval_loss(model, val_loader, device: torch.device, max_batches: int) -> float:
    model.eval()
    total = 0.0
    n = 0
    for x, y in tqdm(val_loader, total=max_batches, desc="eval", unit="batch", leave=False, dynamic_ncols=True):
        if n >= max_batches:
            break
        x = x.to(device)
        y = y.to(device)
        _, loss = model(x, y)
        total += float(loss)
        n += 1
    model.train()
    return total / max(n, 1), n


def _write_eval_result(cfg: Config, step: int, eval_loss: float, eval_ppl: float, batches: int) -> None:
    folder = cfg.train.session_dir / "eval"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"step-{step:06d}.txt"
    body = (
        f"step: {step}\n"
        f"batches: {batches}\n"
        f"loss: {eval_loss:.6f}\n"
        f"perplexity: {eval_ppl:.4f}\n"
    )
    path.write_text(body, encoding="utf-8")
    log_path = folder / "metrics.txt"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(body)
        handle.write("\n")
    tqdm.write(f"eval → {path}")


@torch.no_grad()
def _write_sample(model, tok, cfg: Config, device: torch.device, step: int) -> None:
    model.eval()
    prompt = cfg.train.sample_prompt
    ids = tok.encode(prompt, add_special_tokens=False)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        cfg.train.sample_tokens,
        temperature=cfg.train.sample_temperature,
        top_k=cfg.train.sample_top_k,
    )
    text = tok.decode(out[0].tolist(), skip_special_tokens=False)
    folder = cfg.train.session_dir / "samples"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"step-{step:06d}.txt"
    path.write_text(text + "\n", encoding="utf-8")
    model.train()
    tqdm.write(f"sample → {path}")


def _open_writer(cfg: Config, *, resume: bool) -> SummaryWriter | None:
    log_dir = cfg.train.log_dir
    if log_dir is None:
        return None
    from torch.utils.tensorboard import SummaryWriter

    log_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        for path in log_dir.glob("events.out.tfevents.*"):
            path.unlink(missing_ok=True)
    return SummaryWriter(log_dir=str(log_dir), flush_secs=10)


def run(cfg: Config) -> None:
    load_dotenv(Path(__file__).resolve().parent)
    torch.manual_seed(cfg.train.seed)
    random.seed(cfg.train.seed)
    device = pick_device()
    log("=== train setup ===")
    log(f"session → {cfg.train.session_dir.resolve()}")
    log(f"device  → {device}")
    log("estimating training capacity from dataset size …")
    log_train_capacity(estimate_train_capacity(cfg), cfg)
    log("preparing train loader (encode TinyStories on the fly in CPU workers; first batch may wait on Hub cache)")
    train_iter = iter(build_train_loader(cfg))
    log("building validation loader …")
    val_loader = build_val_loader(cfg)
    log("loading tokenizer for sampling …")
    tok = load_tokenizer(cfg.data.tokenizer, model_max_length=cfg.data.tokenizer_model_max_length)

    session = cfg.train.session_dir
    session.mkdir(parents=True, exist_ok=True)
    checkpoint_path = session / CHECKPOINT_NAME
    resume = cfg.train.resume and checkpoint_path.is_file()

    log("initializing model …")
    model = build_model(cfg.model, infer_core_loops=cfg.infer.core_loops).to(device)
    step = 0
    state: dict | None = None
    if resume:
        state = _load_training_state(checkpoint_path)
        validate_checkpoint_arch(state, cfg)
        model.load_state_dict(model_state_dict_for_load(state["model"]))
        init_msg = f"resumed ← {checkpoint_path}"
    elif cfg.train.init_checkpoint is not None:
        init_path = _checkpoint_path(cfg.train.init_checkpoint)
        state = _load_training_state(init_path)
        validate_checkpoint_arch(state, cfg)
        model.load_state_dict(model_state_dict_for_load(state["model"]))
        init_msg = f"weights ← {init_path} (new session, step 0)"
    else:
        init_msg = "random init"

    if not resume:
        (session / "eval" / "metrics.txt").unlink(missing_ok=True)

    use_amp = device.type == "cuda" and cfg.train.dtype == "fp16"
    optimizer = AdamW(
        _param_groups(model, cfg),
        lr=cfg.train.learning_rate,
        betas=cfg.train.betas,
        eps=cfg.train.eps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    if resume and state is not None:
        optimizer.load_state_dict(state["optimizer"])
        for slot in optimizer.state.values():
            for key, value in slot.items():
                if torch.is_tensor(value):
                    slot[key] = value.to(device)
        if scaler is not None and state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        step = int(state["step"])
        tqdm.write(f"resumed step {step} ← {checkpoint_path}")
    else:
        tqdm.write(init_msg)

    model.train()
    accum = cfg.train.gradient_accumulation
    writer = _open_writer(cfg, resume=resume)
    precision = "fp16" if use_amp else "fp32"
    workers_msg = f"workers {cfg.train.num_workers}"
    if cfg.train.num_workers > 0:
        workers_msg += f"  prefetch {cfg.train.prefetch_factor}"
    log(
        f"train loop: {precision}  seq_len {cfg.model.seq_len}  params {model.count_parameters():,}  "
        f"steps {cfg.train.steps}  batch {cfg.train.batch_size}  accum {accum}  {workers_msg}"
    )
    if cfg.train.log_dir is not None:
        log(f"tensorboard → {cfg.train.log_dir.resolve()}")
    log("=== training ===")

    progress = tqdm(total=cfg.train.steps, initial=step, desc="train", unit="step", dynamic_ncols=True)
    optimizer.zero_grad(set_to_none=True)
    micro = 0
    window_loss = 0.0
    window_ce = 0.0
    window_aux = 0.0
    fetch_ms_window = 0.0
    log_moe_aux = cfg.model.moe.enabled

    while step < cfg.train.steps:
        fetch_start = time.perf_counter()
        x, y = next(train_iter)
        fetch_ms_window += (time.perf_counter() - fetch_start) * 1000.0
        x = x.to(device)
        y = y.to(device)
        lr = _lr_at_step(cfg, step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            if cfg.model.moe.enabled:
                _, ce_loss, aux_loss = model(x, y, return_aux=True)
                loss = ce_loss + cfg.model.moe.aux_loss_coef * aux_loss
            else:
                _, loss = model(x, y)
                ce_loss = loss
                aux_loss = None
        scaled = loss / accum
        if scaler is None:
            scaled.backward()
        else:
            scaler.scale(scaled).backward()
        micro += 1
        window_loss += float(loss.detach())
        if log_moe_aux and ce_loss is not None:
            window_ce += float(ce_loss.detach())
            if aux_loss is not None:
                window_aux += float(aux_loss.detach())

        if micro % accum != 0:
            continue

        loss_value = window_loss / accum
        ce_value = (window_ce / accum) if log_moe_aux else None
        aux_value = (window_aux / accum) if log_moe_aux else None
        window_loss = 0.0
        window_ce = 0.0
        window_aux = 0.0
        if scaler is None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
            optimizer.step()
        else:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        progress.update(1)
        ppl = math.exp(min(loss_value, 20))
        data_ms = fetch_ms_window
        fetch_ms_window = 0.0
        postfix = f"loss {loss_value:.4f}  ppl {ppl:.1f}  lr {lr:.2e}  data {data_ms:.0f}ms"
        if ce_value is not None:
            postfix = f"ce {ce_value:.4f}  aux {aux_value:.4f}  " + postfix
        progress.set_postfix_str(postfix)

        if writer is not None:
            writer.add_scalar("train/loss", loss_value, step)
            if ce_value is not None:
                writer.add_scalar("train/ce_loss", ce_value, step)
            if aux_value is not None:
                writer.add_scalar("train/aux_loss", aux_value, step)
            writer.add_scalar("train/ppl", ppl, step)
            writer.add_scalar("train/lr", lr, step)
            writer.add_scalar("train/data_ms", data_ms, step)

        if cfg.train.eval_steps > 0 and step % cfg.train.eval_steps == 0:
            eval_loss, eval_batches = _eval_loss(model, val_loader, device, cfg.train.eval_batches)
            eval_ppl = math.exp(min(eval_loss, 20))
            tqdm.write(f"eval step {step}: loss {eval_loss:.4f}  ppl {eval_ppl:.1f}")
            _write_eval_result(cfg, step, eval_loss, eval_ppl, eval_batches)
            if writer is not None:
                writer.add_scalar("eval/loss", eval_loss, step)
                writer.add_scalar("eval/ppl", eval_ppl, step)

        if cfg.train.sample_steps > 0 and step % cfg.train.sample_steps == 0:
            _write_sample(model, tok, cfg, device, step)

        if cfg.train.save_steps > 0 and step % cfg.train.save_steps == 0:
            if writer is not None:
                writer.flush()
            _save_checkpoint(checkpoint_path, cfg=cfg, model=model, optimizer=optimizer, scaler=scaler, step=step)
            tqdm.write(f"saved → {checkpoint_path}")

    progress.close()
    _save_checkpoint(checkpoint_path, cfg=cfg, model=model, optimizer=optimizer, scaler=scaler, step=step)
    if writer is not None:
        writer.flush()
        writer.close()
    tqdm.write(f"saved → {checkpoint_path}")


if __name__ == "__main__":
    run(load_config())