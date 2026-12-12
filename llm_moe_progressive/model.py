"""Parcae-style looped decoder: prelude, stable recurrent cores, coda, tied head."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from config import Config, ModelSettings, MoESettings, GPT2_VOCAB_SIZE

ARCHITECTURE = "ParcaeLM"


@dataclass(frozen=True)
class PreviewNode:
    name: str
    shape: str
    params: int
    children: tuple["PreviewNode", ...] = ()
    repeat: int = 1


def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _count_block_active_parameters(block: Block, *, loop_idx: int) -> int:
    """Parameters exercised in one block forward at the given recurrent loop index."""
    total = _count_params(block.attn) + _count_params(block.norm1) + _count_params(block.norm2)
    if not block.use_moe:
        return total + _count_params(block.mlp)
    moe = block.mlp
    router_idx = min(loop_idx, moe.n_routers - 1)
    total += _count_params(moe.routers[router_idx])
    if not moe.experts:
        return total
    expert_n = _count_params(moe.experts[0])
    return total + moe.top_k * expert_n


def _fmt_params(n: int) -> str:
    return f"{n:,}"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return x * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len = max_seq_len

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    def rotate(x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1]
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_out = q * cos + rotate(q) * sin
    k_out = k * cos + rotate(k) * sin
    return q_out, k_out


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelSettings) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)
        self.rope: RotaryEmbedding | None = None
        if cfg.pos_encoding == "rope":
            self.rope = RotaryEmbedding(self.head_dim, cfg.seq_len, cfg.rope_theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(c, dim=-1)
        qh = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        kh = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        vh = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        if self.rope is not None:
            cos, sin = self.rope(t, x.device, x.dtype)
            qh, kh = apply_rope(qh, kh, cos, sin)
        scores = (qh @ kh.transpose(-2, -1)) * (self.head_dim**-0.5)
        mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = self.drop(F.softmax(scores, dim=-1))
        y = attn @ vh
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.drop(self.out_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: ModelSettings) -> None:
        super().__init__()
        self.up = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down(F.gelu(self.up(x))))


class MoELayer(nn.Module):
    """Sparse top-k mixture-of-experts FFN with per-loop router selection."""

    def __init__(self, cfg: ModelSettings, *, n_routers: int) -> None:
        super().__init__()
        moe = cfg.moe
        if n_routers < 1:
            raise ValueError("n_routers must be >= 1")
        self.num_experts = moe.num_experts
        self.top_k = moe.top_k
        self.n_routers = n_routers
        self.experts = nn.ModuleList([MLP(cfg) for _ in range(moe.num_experts)])
        self.routers = nn.ModuleList(
            [nn.Linear(cfg.d_model, moe.num_experts, bias=False) for _ in range(n_routers)]
        )

    def forward(self, x: torch.Tensor, *, loop_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        router_idx = min(loop_idx, self.n_routers - 1)
        router = self.routers[router_idx]
        b, s, d = x.shape
        x_flat = x.reshape(-1, d)
        n_tokens = x_flat.shape[0]
        logits = router(x_flat).float()
        probs = F.softmax(logits, dim=-1)
        topk_probs, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        out = torch.zeros_like(x_flat)
        for expert_idx, expert in enumerate(self.experts):
            token_idx, slot_idx = torch.where(topk_idx == expert_idx)
            if token_idx.numel() == 0:
                continue
            expert_out = expert(x_flat[token_idx])
            weights = topk_weights[token_idx, slot_idx].to(expert_out.dtype).unsqueeze(-1)
            out.index_add_(0, token_idx, expert_out * weights)

        f_e = torch.bincount(topk_idx.reshape(-1), minlength=self.num_experts).float()
        f_e = f_e / max(n_tokens * self.top_k, 1)
        p_e = probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(f_e * p_e)

        return out.reshape(b, s, d), aux_loss.to(dtype=x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: ModelSettings, *, n_routers: int = 1) -> None:
        super().__init__()
        if cfg.norm == "rms":
            self.norm1 = RMSNorm(cfg.d_model)
            self.norm2 = RMSNorm(cfg.d_model)
        else:
            self.norm1 = nn.LayerNorm(cfg.d_model)
            self.norm2 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.use_moe = cfg.moe.enabled
        if self.use_moe:
            self.mlp = MoELayer(cfg, n_routers=n_routers)
        else:
            self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, *, loop_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.norm1(x))
        if self.use_moe:
            mlp_out, aux = self.mlp(self.norm2(x), loop_idx=loop_idx)
            return x + mlp_out, aux
        return x + self.mlp(self.norm2(x)), x.new_zeros(())


class BlockStack(nn.Module):
    def __init__(self, cfg: ModelSettings, n_layers: int, *, n_routers: int = 1) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([Block(cfg, n_routers=n_routers) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor, *, loop_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        aux_sum = x.new_zeros(())
        for block in self.blocks:
            x, aux = block(x, loop_idx=loop_idx)
            aux_sum = aux_sum + aux
        if self.blocks:
            aux_sum = aux_sum / len(self.blocks)
        return x, aux_sum


class StableRecurrentCore(nn.Module):
    """One shared core stack with Parcae-style diagonal stable state injection."""

    def __init__(self, cfg: ModelSettings, n_layers: int, *, n_routers: int) -> None:
        super().__init__()
        self.stack = BlockStack(cfg, n_layers, n_routers=n_routers)
        d = cfg.d_model
        self.log_a = nn.Parameter(torch.zeros(d))
        # softplus(delta_raw) ≈ 0.105 → Ā ≈ 0.90 at init (with log_a = 0).
        target_delta = math.log(1.0 / 0.9)
        self.delta_raw = nn.Parameter(torch.full((d,), math.log(math.expm1(target_delta))))
        self.inject_b = nn.Parameter(torch.full((d,), 0.02))

    def discretize(self) -> tuple[torch.Tensor, torch.Tensor]:
        delta = F.softplus(self.delta_raw)
        a_cont = -torch.exp(self.log_a)
        a_bar = torch.exp(delta * a_cont)
        b_bar = delta * self.inject_b
        return a_bar, b_bar

    def _one_step(self, h: torch.Tensor, e: torch.Tensor, *, loop_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        a_bar, b_bar = self.discretize()
        mixed = h * a_bar + e * b_bar
        return self.stack(mixed, loop_idx=loop_idx)

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        loops_per_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """loops_per_seq: int64 [B] — per-sample recurrence count for this core."""
        if loops_per_seq.ndim != 1:
            raise ValueError("loops_per_seq must be shape [batch]")
        t_max = int(loops_per_seq.max().item())
        if t_max < 1:
            return h, h.new_zeros(())
        aux_steps: list[torch.Tensor] = []
        for t in range(t_max):
            active = t < loops_per_seq
            if not bool(active.any()):
                break
            h_active = h[active]
            e_active = e[active]
            h_next, step_aux = self._one_step(h_active, e_active, loop_idx=t)
            h_out = h.clone()
            h_out[active] = h_next
            h = h_out
            aux_steps.append(step_aux)
        if not aux_steps:
            return h, h.new_zeros(())
        return h, torch.stack(aux_steps).mean()


class TransformerLM(nn.Module):
    def __init__(
        self,
        cfg: ModelSettings,
        *,
        infer_core_loops: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        if infer_core_loops is None:
            infer_core_loops = tuple((lo + hi) // 2 for lo, hi in (c.loops_train for c in cfg.cores))
        if len(infer_core_loops) != cfg.n_cores:
            raise ValueError(f"infer_core_loops length {len(infer_core_loops)} != n_cores {cfg.n_cores}")
        self.infer_core_loops = tuple(int(k) for k in infer_core_loops)

        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = BlockStack(cfg, cfg.prelude.layers, n_routers=1)
        self.prelude_norm = RMSNorm(cfg.d_model) if cfg.norm == "rms" else nn.LayerNorm(cfg.d_model)
        core_modules: list[StableRecurrentCore] = []
        for spec in cfg.cores:
            n_routers = spec.num_routers if spec.num_routers is not None else cfg.moe.num_routers
            core_modules.append(StableRecurrentCore(cfg, spec.layers, n_routers=n_routers))
        self.cores = nn.ModuleList(core_modules)
        self.coda_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.coda = BlockStack(cfg, cfg.coda.layers, n_routers=1)
        if cfg.norm == "rms":
            self.norm_f = RMSNorm(cfg.d_model)
        else:
            self.norm_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        self._init_weights()

    def _expected_unroll_depth(self) -> float:
        m = self.cfg
        unroll = float(m.prelude.layers + m.coda.layers)
        for spec in m.cores:
            lo, hi = spec.loops_train
            unroll += spec.layers * (0.5 * (lo + hi))
        return unroll

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
        nn.init.eye_(self.coda_proj.weight)
        residual_std = std / (2 * max(self._expected_unroll_depth(), 1.0)) ** 0.5
        for stack in (self.prelude, self.coda, *[c.stack for c in self.cores]):
            for block in stack.blocks:
                nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
                if block.use_moe:
                    for expert in block.mlp.experts:
                        nn.init.normal_(expert.down.weight, mean=0.0, std=residual_std)
                else:
                    nn.init.normal_(block.mlp.down.weight, mean=0.0, std=residual_std)

    def embed_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        return self.embed(idx)

    def _sample_train_loops(self, batch_size: int, device: torch.device) -> torch.Tensor:
        m = self.cfg
        cols: list[torch.Tensor] = []
        for lo, hi in (spec.loops_train for spec in m.cores):
            cols.append(torch.randint(lo, hi + 1, (batch_size,), device=device, dtype=torch.long))
        return torch.stack(cols, dim=1)

    def _fixed_infer_loops(self, batch_size: int, device: torch.device) -> torch.Tensor:
        vals = torch.tensor(self.infer_core_loops, device=device, dtype=torch.long)
        return vals.unsqueeze(0).expand(batch_size, -1).contiguous()

    def _loops_for_forward(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.training:
            return self._sample_train_loops(batch_size, device)
        return self._fixed_infer_loops(batch_size, device)

    def forward_body(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.drop(self.embed_hidden(idx))
        pre, aux_pre = self.prelude(x, loop_idx=0)
        e = self.prelude_norm(pre)
        aux_parts: list[torch.Tensor] = [aux_pre]
        b, _t, d = e.shape
        h = torch.randn(b, _t, d, device=e.device, dtype=e.dtype) * self.cfg.init_std
        loops = self._loops_for_forward(b, idx.device)
        for core_idx, core in enumerate(self.cores):
            h, core_aux = core(h, e, loops[:, core_idx])
            aux_parts.append(core_aux)
        h = self.coda_proj(h)
        h, aux_coda = self.coda(h, loop_idx=0)
        aux_parts.append(aux_coda)
        aux_loss = torch.stack(aux_parts).mean()
        return self.norm_f(h), aux_loss

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        x, aux_loss = self.forward_body(idx)
        logits = self.logits(x)
        ce_loss: torch.Tensor | None = None
        if targets is not None:
            ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        if return_aux:
            return logits, ce_loss, aux_loss
        if ce_loss is None:
            return logits, None
        moe = self.cfg.moe
        if self.training and moe.enabled and moe.aux_loss_coef > 0.0:
            total = ce_loss + moe.aux_loss_coef * aux_loss
            return logits, total
        return logits, ce_loss

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        stop_id: int | None = None,
        on_token: Callable[[int], None] | None = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                i = idx[:, -self.cfg.seq_len :]
                logits, _ = self(i)
                logits = logits[:, -1, :] / max(temperature, 1e-8)
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
                idx = torch.cat([idx, next_id], dim=1)
                token_id = int(next_id.item())
                if on_token is not None:
                    on_token(token_id)
                if stop_id is not None and token_id == stop_id:
                    break
        finally:
            self.train(was_training)
        return idx

    def count_parameters(self) -> int:
        return _count_params(self)

    def count_parameters_breakdown(self) -> tuple[int, int, int]:
        """Trainable counts: (embedding table, transformer stack, output head)."""
        embed_n = _count_params(self.embed)
        head_n = _count_params(self.lm_head)
        transformer_n = (
            _count_params(self.prelude)
            + _count_params(self.prelude_norm)
            + sum(_count_params(c) for c in self.cores)
            + _count_params(self.coda_proj)
            + _count_params(self.coda)
            + _count_params(self.norm_f)
        )
        return embed_n, transformer_n, head_n

    def count_active_parameters(self) -> int:
        """Parameter elements used in one eval forward with ``infer_core_loops``.

        MoE FFNs count one router (selected by loop index) and ``top_k`` experts per
        layer pass; attention, norms, embed, and lm_head are counted each time they run.
        """
        total = (
            _count_params(self.embed)
            + _count_params(self.lm_head)
            + _count_params(self.prelude_norm)
            + _count_params(self.coda_proj)
            + _count_params(self.norm_f)
        )
        for block in self.prelude.blocks:
            total += _count_block_active_parameters(block, loop_idx=0)
        for core_idx, core in enumerate(self.cores):
            total += core.log_a.numel() + core.delta_raw.numel() + core.inject_b.numel()
            loops = int(self.infer_core_loops[core_idx])
            for loop_idx in range(loops):
                for block in core.stack.blocks:
                    total += _count_block_active_parameters(block, loop_idx=loop_idx)
        for block in self.coda.blocks:
            total += _count_block_active_parameters(block, loop_idx=0)
        return total

    def _preview_block_node(self, block: Block, *, name: str, batch_size: int, seq_len: int) -> PreviewNode:
        m = self.cfg
        bt = f"[{batch_size}, {seq_len}, {m.d_model}]"
        norm_label = "RMSNorm" if m.norm == "rms" else "LayerNorm"
        head_d = m.d_model // m.n_head
        attn = block.attn
        attn_shape = f"{m.n_head} heads  {bt} → {bt}"
        if m.pos_encoding == "rope":
            attn_children = (
                PreviewNode("qkv", f"Linear {m.d_model}→{3 * m.d_model}", _count_params(attn.qkv)),
                PreviewNode("rope", f"θ={m.rope_theta:g}  head_dim {head_d}", 0),
                PreviewNode("out_proj", f"Linear {m.d_model}→{m.d_model}", _count_params(attn.out_proj)),
            )
        else:
            attn_children = (
                PreviewNode("qkv", f"Linear {m.d_model}→{3 * m.d_model}", _count_params(attn.qkv)),
                PreviewNode("out_proj", f"Linear {m.d_model}→{m.d_model}", _count_params(attn.out_proj)),
            )
        if block.use_moe:
            moe = block.mlp
            expert_n = _count_params(moe.experts[0]) if moe.experts else 0
            router_n = sum(_count_params(r) for r in moe.routers)
            mlp_children = (
                PreviewNode(
                    "routers",
                    f"{moe.n_routers}× Linear {m.d_model}→{moe.num_experts}  (loop i → min(i,T-1))",
                    router_n,
                ),
                PreviewNode(
                    "experts",
                    f"{moe.num_experts}× MLP  top_k={moe.top_k} active",
                    _count_params(moe),
                    (
                        PreviewNode(
                            "expert0",
                            f"{m.d_model}→{m.d_ff}→{m.d_model}",
                            expert_n,
                        ),
                    ),
                ),
            )
            mlp_shape = f"MoE E={moe.num_experts} k={moe.top_k}  T={moe.n_routers} routers"
            mlp_params = _count_params(moe)
        else:
            mlp_children = (
                PreviewNode("up", f"Linear {m.d_model}→{m.d_ff}", _count_params(block.mlp.up)),
                PreviewNode("gelu", "GELU", 0),
                PreviewNode("down", f"Linear {m.d_ff}→{m.d_model}", _count_params(block.mlp.down)),
            )
            mlp_shape = f"{m.d_model}→{m.d_ff}→{m.d_model}"
            mlp_params = _count_params(block.mlp)
        return PreviewNode(
            name,
            f"{bt}  (+2 residuals)",
            _count_params(block),
            (
                PreviewNode("norm1", norm_label, _count_params(block.norm1)),
                PreviewNode("attn", attn_shape, _count_params(attn), attn_children),
                PreviewNode("norm2", norm_label, _count_params(block.norm2)),
                PreviewNode("mlp", mlp_shape, mlp_params, mlp_children),
            ),
        )

    def _preview_stack_nodes(self, stack: BlockStack, *, segment: str, batch_size: int, seq_len: int) -> list[PreviewNode]:
        return [
            self._preview_block_node(block, name=f"{segment}/L{i}", batch_size=batch_size, seq_len=seq_len)
            for i, block in enumerate(stack.blocks)
        ]

    def _preview_core_node(
        self,
        core: StableRecurrentCore,
        core_index: int,
        *,
        batch_size: int,
        seq_len: int,
    ) -> PreviewNode:
        spec = self.cfg.cores[core_index]
        infer_loops = self.infer_core_loops[core_index]
        stable_n = int(core.log_a.numel() + core.delta_raw.numel() + core.inject_b.numel())
        layer_nodes = self._preview_stack_nodes(
            core.stack,
            segment=f"core{core_index}",
            batch_size=batch_size,
            seq_len=seq_len,
        )
        loops_note = f"train {spec.loops_train}  infer {infer_loops}  (loops reuse these weights)"
        return PreviewNode(
            f"core{core_index}",
            f"{spec.layers} block layers  {loops_note}",
            _count_params(core),
            (
                PreviewNode(
                    "stable",
                    "Ā,B̄ diagonal (log_a, delta_raw, inject_b)",
                    stable_n,
                ),
                *layer_nodes,
            ),
        )

    def preview_tree(self, batch_size: int, seq_len: int) -> PreviewNode:
        m = self.cfg
        b, t = batch_size, seq_len
        bt = f"[{b}, {t}"
        norm_label = "RMSNorm" if m.norm == "rms" else "LayerNorm"
        head_params = _count_params(self.lm_head)
        prelude_layers = self._preview_stack_nodes(self.prelude, segment="prelude", batch_size=b, seq_len=t)
        core_nodes = [self._preview_core_node(core, i, batch_size=b, seq_len=t) for i, core in enumerate(self.cores)]
        coda_layers = self._preview_stack_nodes(self.coda, segment="coda", batch_size=b, seq_len=t)
        return PreviewNode(
            "ParcaeLM",
            f"{bt}] int64 → [{b}, {t}, {m.vocab_size}]",
            self.count_parameters(),
            (
                PreviewNode("embed", f"[{b}, {t}] int64 → {bt}, {m.d_model}]", _count_params(self.embed)),
                PreviewNode(
                    "prelude",
                    f"{m.prelude.layers} transformer layers",
                    _count_params(self.prelude),
                    tuple(prelude_layers),
                ),
                PreviewNode("prelude_norm", f"{norm_label} on e", _count_params(self.prelude_norm)),
                PreviewNode(
                    "cores",
                    f"{m.n_cores} recurrent units (weight-tied across loops)",
                    sum(_count_params(c) for c in self.cores),
                    tuple(core_nodes),
                ),
                PreviewNode("coda_proj", f"Linear {m.d_model}→{m.d_model} (C)", _count_params(self.coda_proj)),
                PreviewNode(
                    "coda",
                    f"{m.coda.layers} transformer layers",
                    _count_params(self.coda),
                    tuple(coda_layers),
                ),
                PreviewNode("norm_f", norm_label, _count_params(self.norm_f)),
                PreviewNode("head", "lm_head", head_params),
            ),
        )


def build_model(
    cfg: ModelSettings,
    *,
    infer_core_loops: tuple[int, ...] | None = None,
) -> TransformerLM:
    return TransformerLM(cfg, infer_core_loops=infer_core_loops)


def _stack_from_checkpoint(state: dict[str, Any], m: ModelSettings) -> tuple[Any, tuple[Any, ...], Any]:
    from config import CoreSpec, LayerSegment

    cores_raw = state.get("cores")
    if isinstance(cores_raw, list) and cores_raw and isinstance(cores_raw[0], dict) and "layers" in cores_raw[0]:
        prelude_raw = state.get("prelude", {"layers": m.prelude.layers})
        coda_raw = state.get("coda", {"layers": m.coda.layers})
        prelude = LayerSegment(layers=int(prelude_raw["layers"]))
        coda = LayerSegment(layers=int(coda_raw["layers"]))
        cores = tuple(
            CoreSpec(
                layers=int(item["layers"]),
                loops_train=(int(item["loops_train"][0]), int(item["loops_train"][1])),
                num_routers=int(item["num_routers"]) if item.get("num_routers") is not None else None,
            )
            for item in cores_raw
        )
        return prelude, cores, coda
    prelude = LayerSegment(layers=int(state.get("prelude_layers", m.prelude.layers)))
    coda = LayerSegment(layers=int(state.get("coda_layers", m.coda.layers)))
    n_cores = int(state.get("n_cores", m.n_cores))
    core_layers = int(state.get("core_layers", m.cores[0].layers if m.cores else 3))
    if "core_loops_train" in state:
        pairs = tuple((int(p[0]), int(p[1])) for p in state["core_loops_train"])
    else:
        lo = int(state.get("core_loops_train_min", m.cores[0].loops_train[0]))
        hi = int(state.get("core_loops_train_max", m.cores[0].loops_train[1]))
        pairs = ((lo, hi),) * n_cores
    cores = tuple(CoreSpec(layers=core_layers, loops_train=pair) for pair in pairs)
    return prelude, cores, coda


def load_model(
    path: Any,
    device: torch.device,
    model_cfg: ModelSettings,
    *,
    infer_core_loops: tuple[int, ...] | None = None,
) -> TransformerLM:
    state = torch.load(path, map_location="cpu", weights_only=False)
    loops = infer_core_loops
    if loops is None and "infer_core_loops" in state:
        loops = tuple(int(x) for x in state["infer_core_loops"])
    model = build_model(model_cfg, infer_core_loops=loops)
    model.load_state_dict(model_state_dict_for_load(state["model"]))
    return model.to(device)


def _moe_from_checkpoint(state: dict[str, Any], fallback: MoESettings) -> MoESettings:
    raw = state.get("moe")
    if not isinstance(raw, dict):
        return fallback
    return MoESettings(
        num_experts=int(raw.get("num_experts", fallback.num_experts)),
        top_k=int(raw.get("top_k", fallback.top_k)),
        num_routers=int(raw.get("num_routers", fallback.num_routers)),
        aux_loss_coef=float(raw.get("aux_loss_coef", fallback.aux_loss_coef)),
    )


def model_settings_from_checkpoint(state: dict[str, Any], cfg: Config) -> ModelSettings:
    m = cfg.model
    prelude, cores, coda = _stack_from_checkpoint(state, m)
    return ModelSettings(
        name=str(state.get("model_size", m.name)),
        vocab_size=int(state.get("vocab_size", m.vocab_size)),
        d_model=int(state.get("d_model", m.d_model)),
        prelude=prelude,
        cores=cores,
        coda=coda,
        n_head=int(state.get("n_head", m.n_head)),
        d_ff=int(state.get("d_ff", m.d_ff)),
        seq_len=int(state.get("seq_len", state.get("block_size", m.seq_len))),
        bias=bool(state.get("bias", m.bias)),
        dropout=float(state.get("dropout", m.dropout)),
        norm=str(state.get("norm", m.norm)),
        pos_encoding=str(state.get("pos_encoding", m.pos_encoding)),
        rope_theta=float(state.get("rope_theta", m.rope_theta)),
        init_std=float(state.get("init_std", m.init_std)),
        moe=_moe_from_checkpoint(state, m.moe),
    )


def model_state_dict_for_load(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Adapt legacy tied checkpoints (no lm_head) by copying embed weights into the head."""
    if "lm_head.weight" in state:
        return state
    if "embed.weight" not in state:
        raise ValueError("checkpoint has neither lm_head.weight nor embed.weight")
    out = dict(state)
    out["lm_head.weight"] = state["embed.weight"].detach().clone()
    return out


def validate_checkpoint_arch(state: dict[str, Any], cfg: Config) -> None:
    m = cfg.model
    arch = str(state.get("architecture", ""))
    if arch and arch != ARCHITECTURE:
        raise ValueError(
            f"checkpoint architecture {arch!r} does not match {ARCHITECTURE!r}. "
            "Delete the session last.pt and train a new Parcae model."
        )
    if "n_layer" in state and "prelude" not in state and "prelude_layers" not in state:
        raise ValueError(
            f"checkpoint is a flat {state.get('n_layer')}-layer model, not Parcae. "
            "Delete this session's last.pt and train again."
        )
    if "embed_rank" in state and int(state["embed_rank"]) != m.d_model:
        raise ValueError("checkpoint uses factorised embeddings; start a new session.")
    checks = {
        "vocab_size": m.vocab_size,
        "d_model": m.d_model,
        "n_head": m.n_head,
        "d_ff": m.d_ff,
    }
    for key, expected in checks.items():
        if key in state and int(state[key]) != expected:
            raise ValueError(f"checkpoint {key}={state[key]} does not match config {expected}")
    if "prelude" in state:
        if int(state["prelude"]["layers"]) != m.prelude.layers:
            raise ValueError("checkpoint prelude.layers does not match config")
    elif "prelude_layers" in state and int(state["prelude_layers"]) != m.prelude.layers:
        raise ValueError("checkpoint prelude_layers does not match config")
    if "coda" in state:
        if int(state["coda"]["layers"]) != m.coda.layers:
            raise ValueError("checkpoint coda.layers does not match config")
    elif "coda_layers" in state and int(state["coda_layers"]) != m.coda.layers:
        raise ValueError("checkpoint coda.layers does not match config")
    cores_raw = state.get("cores")
    if isinstance(cores_raw, list) and cores_raw and isinstance(cores_raw[0], dict) and "layers" in cores_raw[0]:
        if len(cores_raw) != m.n_cores:
            raise ValueError("checkpoint cores count does not match config")
        for idx, (item, expected) in enumerate(zip(cores_raw, m.cores, strict=True)):
            if int(item["layers"]) != expected.layers:
                raise ValueError(f"checkpoint cores[{idx}].layers does not match config")
    elif "n_cores" in state and int(state["n_cores"]) != m.n_cores:
        raise ValueError("checkpoint n_cores does not match config")

    ckpt_moe_raw = state.get("moe")
    ckpt_moe_enabled = (
        isinstance(ckpt_moe_raw, dict) and int(ckpt_moe_raw.get("num_experts", 1)) > 1
    )
    has_moe_weights = False
    model_raw = state.get("model")
    if isinstance(model_raw, dict):
        has_moe_weights = any(".routers." in key for key in model_raw)
    if m.moe.enabled and not (ckpt_moe_enabled or has_moe_weights):
        raise ValueError(
            "config expects MoE but checkpoint has no MoE weights. "
            "Start a new session or train from scratch."
        )
    if not m.moe.enabled and (ckpt_moe_enabled or has_moe_weights):
        raise ValueError("checkpoint is MoE but active config preset is dense (moe disabled).")
    if isinstance(ckpt_moe_raw, dict) and m.moe.enabled:
        for key, attr in (
            ("num_experts", "num_experts"),
            ("top_k", "top_k"),
            ("num_routers", "num_routers"),
        ):
            if key in ckpt_moe_raw and int(ckpt_moe_raw[key]) != getattr(m.moe, attr):
                raise ValueError(f"checkpoint moe.{key} does not match config")


def render_preview_tree(node: PreviewNode, *, prefix: str = "", is_last: bool = True) -> list[str]:
    branch = "└─" if is_last else "├─"
    repeat = f"{node.repeat}× " if node.repeat > 1 else ""
    lines = [f"{prefix}{branch} {repeat}{node.name:<10} {node.shape:<52} {_fmt_params(node.params)}"]
    child_prefix = prefix + ("   " if is_last else "│  ")
    children = node.children
    for index, child in enumerate(children):
        lines.extend(render_preview_tree(child, prefix=child_prefix, is_last=index == len(children) - 1))
    return lines


def sum_tree_params(node: PreviewNode) -> int:
    if not node.children:
        return node.params
    return sum(sum_tree_params(c) for c in node.children)