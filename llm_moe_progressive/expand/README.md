# expand

Duplicate each recurrent **core** once in the stack:

`[core₀, core₁, …]` → `[core₀, core₀', core₁, core₁', …]`

Layer counts **inside** each core are unchanged. `loops_train` and any `num_routers` override are copied with each core.

On each copied core (odd indices `2i+1`), `attn.out_proj` and every MoE expert's `down` projection are **zero-initialized**, including their biases if enabled. Other weights, including router weights, are copied.

## Usage

From `llm_moe_progressive`:

```bash
uv run python expand/expand_depth.py \
  --checkpoint training_session/last.pt \
  --source-preset tiny \
  --target-preset tiny1 \
  --write-config \
  --expand-infer-loops
```

Writes **`training_session/last_tiny1.pt`** by default (same folder as `--checkpoint`; original `last.pt` unchanged).

- Output keeps the global **step** and **scaler** when present; **gradients** are cleared. If the checkpoint contains an optimizer, existing AdamW states are preserved and every copied parameter starts with zero moments and step, even if its source never received a gradient.
- `--write-config` adds `models.tiny1` when missing.
- `--expand-infer-loops` (or `--write-config`) doubles loops in the checkpoint and sets `infer.core_loops.<target-preset>` in `config.yaml`.
- Optional `--output training_session/last.pt` only if you intend to replace the file yourself.

Then switch to **tiny1** in the same session folder (keeps optimizer + step):

```bash
mv training_session/last.pt training_session/last_tiny.pt   # optional backup
mv training_session/last_tiny1.pt training_session/last.pt
```

```yaml
model: tiny1
infer:
  core_loops:
    tiny: [2, 4]          # source preset
    tiny1: [2, 2, 4, 4]   # written by expand_depth.py
train:
  session_dir: training_session
  resume: true
```

## Core layer expand (`expand_core_layers.py`)

Increase depth **inside one recurrent core** (`--core-index`) by duplicating its middle layer `mid = n // 2` immediately after the original:

Example for a 3-layer core (`mid = 1`):

`[L0, L1, L2]` → `[L0, L1, L1', L2]`

- `L1'` (index `mid + 1`) copies layer `mid` with **`attn.out_proj` and every MoE expert's `down` projection zero-initialized**, including biases if enabled.
- Existing and shifted layers (`0..mid`, `mid+2..n`, other cores, non-core params) preserve their weights and AdamW states.
- The duplicated layer `mid + 1` starts with zero-initialized AdamW states (`m = 0`, `v = 0`, `step = 0`).

```bash
uv run python expand/expand_core_layers.py \
  --checkpoint training_session/last.pt \
  --source-preset tiny_2 \
  --target-preset tiny_2_c0 \
  --core-index 0 \
  --write-config
```

Writes `last_<target-preset>.pt` next to the source checkpoint.

## Width expand (`expand_width.py`)

Double **`d_model`** and **`n_head`**, preserving `head_dim`, depth, and core count. Dense presets also double `d_ff`; MoE presets keep the per-expert `d_ff` and the expert and router counts unchanged.

- **MoE expert up/gate and router:** duplicate input columns and divide by two; any bias stays unchanged.
- **MoE expert down:** duplicate output rows, including bias if enabled.
- **Embedding and LM head:** duplicate hidden columns.
- **Norms and stable core vectors:** duplicate entries.
- **Attention and dense FFNs:** duplicate weights block-diagonally (Q/K/V individually).

```bash
uv run python expand/expand_width.py \
  --checkpoint training_session_1/last.pt \
  --source-preset tiny_1 \
  --target-preset tiny_1_2x \
  --write-config
```

Writes `last_<target-preset>.pt` next to the source checkpoint; optimizer moments follow the same expansion.

## Expert expand (`expand_experts.py`)

Double a MoE preset's expert count and `top_k` (for example, **32 → 64 experts** and **2 → 4 active experts**). Expert `i` stays unchanged, and its copy is appended at `i + E`. Each copied weight adds independent Gaussian noise with standard deviation `0.01 × std(source_weight)`; copied biases stay unchanged. Every router appends an identical copy of its expert rows, and routing weights are still normalized over the selected experts. Router counts do not change.

```bash
uv run python expand/expand_experts.py \
  --checkpoint training_session/last.pt \
  --source-preset stage_a \
  --target-preset stage_b \
  --write-config
```

The script writes `last_<target-preset>.pt` beside the source unless `--output` is supplied. `--seed` controls the perturbations (default `0`). If the source has AdamW state, original states are preserved, router moments are duplicated by row, and appended experts start with zero moments and step. `--write-config` saves the target preset and its inference loop settings without switching the active preset or modifying the source checkpoint.

## Router expand (`expand_routers.py`)

Append one router to every layer in every recurrent MoE core. Each new router copies that layer's last router and adds Gaussian noise with standard deviation `0.01 × std(source_weight)`. The stage's router count and any per-core overrides each increase by one. Prelude and coda keep one router per block.

```bash
uv run python expand/expand_routers.py \
  --checkpoint training_session/last.pt \
  --source-preset stage_a \
  --target-preset stage_b \
  --write-config
```

The output and `--seed` work like `expand_experts.py`. Existing weights and optimizer states stay unchanged, and new router AdamW moments and step start at zero. If a core had `T` routers, the new router first runs at zero-based loop index `T`, so it needs at least `T + 1` recurrence passes. The script does not increase the configured training or inference loop counts.