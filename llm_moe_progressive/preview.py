"""Print architecture tree, parameter counts, dummy forward, and sample batches."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
from pathlib import Path

import torch

from config import CONFIG_PATH, Config, load_config, load_dotenv
from data import build_train_loader, format_batch_preview, load_tokenizer
from model import build_model


def _run_dummy_forward(model, batch_size: int, seq_len: int, device: torch.device) -> tuple[bool, str]:
    idx = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
    idx.random_(0, model.cfg.vocab_size)
    with torch.no_grad():
        logits, loss = model(idx)
    loss_str = "None" if loss is None else f"{float(loss):.4f}"
    shapes = f"logits {tuple(logits.shape)}  loss={loss_str}  finite={bool(torch.isfinite(logits).all())}"
    expected = (batch_size, seq_len, model.cfg.vocab_size)
    ok = tuple(logits.shape) == expected and torch.isfinite(logits).all()
    return ok, shapes


def run(cfg: Config) -> None:
    load_dotenv(Path(__file__).resolve().parent)
    torch.set_grad_enabled(False)
    m = cfg.model
    batch_size = cfg.preview.batch_size
    device = torch.device("cpu")
    model = build_model(m, infer_core_loops=cfg.infer.core_loops).to(device)
    model.eval()

    tree = model.preview_tree(batch_size, m.seq_len)
    actual = model.count_parameters()
    print("\n=== Architecture (data flow) ===", flush=True)
    b, t = batch_size, m.seq_len
    print(
        f"ParcaeLM       [{b}, {t}] int64 → [{b}, {t}, {m.vocab_size}]"
        f"{'':<18} {actual:,}",
        flush=True,
    )

    def walk(node, prefix: str, is_last: bool) -> None:
        branch = "└─" if is_last else "├─"
        repeat = f"{node.repeat}× " if node.repeat > 1 else ""
        print(f"{prefix}{branch} {repeat}{node.name:<10} {node.shape:<52} {node.params:,}", flush=True)
        child_prefix = prefix + ("   " if is_last else "│  ")
        for i, child in enumerate(node.children):
            walk(child, child_prefix, i == len(node.children) - 1)

    for i, child in enumerate(tree.children):
        walk(child, "", i == len(tree.children) - 1)

    if tree.params != actual:
        print(f"\nWARNING: root tree params ({tree.params}) != model ({actual})", flush=True)

    embed_n, transformer_n, head_n = model.count_parameters_breakdown()
    breakdown_sum = embed_n + transformer_n + head_n
    print("\n=== Parameters ===", flush=True)
    print(f"embed:       {embed_n:,}", flush=True)
    print(f"transformer: {transformer_n:,}", flush=True)
    print(f"head:        {head_n:,}", flush=True)
    print(f"trainable:   {actual:,}", flush=True)
    active = model.count_active_parameters()
    print(f"active:      {active:,}  (eval, infer loops {list(cfg.infer.core_loops)})", flush=True)
    if breakdown_sum != actual:
        print(f"WARNING: breakdown sum ({breakdown_sum:,}) != trainable ({actual:,})", flush=True)

    ok, shapes = _run_dummy_forward(model, batch_size, m.seq_len, device)
    print("\n=== Dummy forward ===", flush=True)
    print(shapes, flush=True)
    if not ok:
        raise RuntimeError("dummy forward shape or finiteness check failed")

    print("\n=== Config (model) ===", flush=True)
    print(f"preset:          {m.name}", flush=True)
    print(f"vocab_size:      {m.vocab_size}", flush=True)
    print(f"d_model:         {m.d_model}", flush=True)
    print(f"prelude.layers:  {m.prelude.layers}", flush=True)
    for i, core in enumerate(m.cores):
        print(f"cores[{i}]:       layers {core.layers}  loops_train {core.loops_train}", flush=True)
    print(f"coda.layers:     {m.coda.layers}", flush=True)
    print(f"infer loops:     {cfg.infer.core_loops}", flush=True)
    print(f"static_blocks:   {m.static_block_count}", flush=True)
    print(f"n_head:          {m.n_head}", flush=True)
    print(f"d_ff:            {m.d_ff}", flush=True)
    print(f"seq_len:         {m.seq_len}", flush=True)
    if m.moe.enabled:
        print(
            f"moe:             E={m.moe.num_experts}  top_k={m.moe.top_k}  "
            f"routers={m.moe.num_routers}  aux_coef={m.moe.aux_loss_coef}",
            flush=True,
        )

    preview_dir = Path("preview") / "training"
    preview_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(cfg.data.tokenizer, model_max_length=cfg.data.tokenizer_model_max_length)
    loader = build_train_loader(
        cfg,
        batch_size=cfg.preview.batch_size,
        max_train_rows=cfg.preview.max_tokenize_rows,
    )
    it = iter(loader)
    saved = 0
    for batch_index in range(cfg.preview.batches):
        x, y = next(it)
        path = preview_dir / f"batch-{batch_index:02d}.txt"
        body = format_batch_preview(tok, x, y)
        path.write_text(body, encoding="utf-8")
        saved += 1
        print(f"\n=== Training batch {batch_index} ===", flush=True)
        print(body, flush=True)
        print(f"saved → {path.resolve()}", flush=True)



def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preview tiny LM architecture and data")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args(argv)
    run(load_config(args.config))


if __name__ == "__main__":
    main()