# llm_moe_progressive

Parcae-style looped decoder (prelude → stable recurrent cores → coda) with full GPT-2 vocab embed + separate `lm_head`, trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).

The **GPT-2 tokenizer** comes from Hugging Face (`data.tokenizer: gpt2`) and is **not trained**. Stories are **encoded on the fly** during training in CPU `DataLoader` workers (`train.num_workers`, `train.prefetch_factor`).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.11.

```bash
cd llm_moe_progressive
uv sync
```

Add `HF_TOKEN=...` to `.env` in this folder for Hugging Face dataset access.

## Commands

```bash
uv run llm-moe preview
uv run llm-moe train
uv run llm-moe test
uv run llm-moe infer
uv run llm-moe infer --prompt "Lily had a blue ball"
uv run python infer.py
uv run python infer.py "Lily had a blue ball"
```

`infer` continues `infer.prompt` from `config.yaml` (`Once upon a time` unless you pass a prompt). It loads `infer.source_model` and stops at the end-of-text token or after `infer.max_new_tokens`. `infer.py` takes the same starting string as a positional argument or as `--prompt`.

`preview` prints a data-flow architecture tree (repeated blocks shown as `N×`), parameter counts per layer, a dummy forward, and writes sample batches under `preview/training/`.

Checkpoints and TensorBoard scalars live in `train.session_dir` (default `training_session/`), with `last.pt` for resume.

**Resume:** `resume: true` and `last.pt` in `train.session_dir` continues step and optimizer.

**New session from a prior run:** set `init_checkpoint` to that session’s `last.pt` (or the folder), point `session_dir` at a new folder, and set `resume: false`, or run:

```bash
uv run llm-moe train --init-checkpoint training_session
```

Local `session_dir/last.pt` with `resume: true` still takes precedence over `init_checkpoint`.

## Config

All hyperparameters are in `config.yaml`. Under `models`, shared fields live in **`models.defaults`** (`vocab_size`, `norm`, `pos_encoding`, `rope_theta`, `init_std`, `seq_len`, `bias`, `dropout`, prelude/coda layer counts). Each preset (`stage_1`, `stage_2`, …) sets what varies per stage (typically `d_model`, `d_ff`, `n_head`, `cores`).

The default `tiny` preset is a **Parcae-style** stack:

Model shape uses three sibling sections (defaults or per preset):

```yaml
prelude:
  layers: 2
cores:
  - layers: 3
    loops_train: [2, 6]
  - layers: 4
    loops_train: [3, 5]
coda:
  layers: 2
```

- **prelude** — embed + blocks, then `prelude_norm` on conditioning `e`.
- **cores** — one list entry per recurrent core (count = `len(cores)`). Each entry sets its own transformer depth and training loop range `[min, max]`. Steps use stable `Ā` / `B̄` injection; `h₀` is Gaussian noise.
- **coda** — `coda_proj` + blocks, then `lm_head` logits.

For an MoE preset, every prelude and coda block has exactly one router. Only recurrent blocks use the preset's `moe.num_routers` (or a core's `num_routers` override). Each recurrent block shares its experts across loops and uses router `min(i, T - 1)` on zero-based loop `i`.

At inference, set fixed depths per preset under `infer.core_loops` (map of preset name → one integer per core). Training and `infer` use the loops for the active `model:` preset. Old flat `n_layer` checkpoints are incompatible — delete `last.pt` and start a fresh `session_dir`.

### Overfit sanity check (10-row local data)

Same pattern as `floorplan_bernoulli`: pick `data.dataset`, set `data.source` to `auto`, `local`, or `hub`. Local sets are registered by name (`test_data` → `test_data/stories.jsonl`).

```yaml
data:
  dataset: test_data
  source: auto
  text_column: text
```

TinyStories:

```yaml
data:
  dataset: roneneldan/TinyStories
  source: auto
```

Train and eval both read the same local file for `test_data`. Expect train/eval loss to fall sharply if optimization and the model are working.

For a tiny corpus use e.g. `batch_size: 2`, `gradient_accumulation: 1`, `weight_decay: 0`, `steps: 1000`, and a fresh `session_dir`. Lower `seq_len` (e.g. 64) if capacity shows zero full batches.