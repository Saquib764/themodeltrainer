"""Load config.yaml into typed settings."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import yaml

_PACKAGE_DIR = Path(__file__).resolve().parent

GPT2_VOCAB_SIZE = 50_257

MODEL_DEFAULTS_KEY = "defaults"


def _project_dir() -> Path:
    if (_PACKAGE_DIR / "pyproject.toml").is_file():
        return _PACKAGE_DIR
    cwd = Path.cwd()
    if (cwd / "config.yaml").is_file():
        return cwd
    return _PACKAGE_DIR


CONFIG_PATH = _project_dir() / "config.yaml"


@dataclass(frozen=True)
class LayerSegment:
    layers: int


@dataclass(frozen=True)
class MoESettings:
    num_experts: int
    top_k: int
    num_routers: int
    aux_loss_coef: float

    @property
    def enabled(self) -> bool:
        return self.num_experts > 1


@dataclass(frozen=True)
class CoreSpec:
    layers: int
    loops_train: tuple[int, int]
    num_routers: int | None = None


@dataclass(frozen=True)
class ModelSettings:
    name: str
    vocab_size: int
    d_model: int
    prelude: LayerSegment
    cores: tuple[CoreSpec, ...]
    coda: LayerSegment
    n_head: int
    d_ff: int
    seq_len: int
    bias: bool
    dropout: float
    norm: str
    pos_encoding: str
    rope_theta: float
    init_std: float
    moe: MoESettings

    @property
    def n_cores(self) -> int:
        return len(self.cores)

    @property
    def static_block_count(self) -> int:
        return self.prelude.layers + sum(c.layers for c in self.cores) + self.coda.layers


@dataclass(frozen=True)
class DataSettings:
    dataset: str
    source: str
    text_column: str
    train_split: str
    val_split: str
    tokenizer: str
    tokenizer_model_max_length: int
    streaming: bool
    max_train_rows: int | None
    max_val_rows: int | None
    seed: int


@dataclass(frozen=True)
class TrainSettings:
    session_dir: Path
    log_dir: Path | None
    steps: int
    batch_size: int
    gradient_accumulation: int
    learning_rate: float
    min_learning_rate: float
    warmup_steps: int
    lr_schedule: str
    weight_decay: float
    decay_embeddings: bool
    betas: tuple[float, float]
    eps: float
    max_grad_norm: float
    dtype: str
    resume: bool
    init_checkpoint: Path | None
    save_steps: int
    eval_steps: int
    eval_batches: int
    sample_steps: int
    sample_prompt: str
    sample_tokens: int
    sample_temperature: float
    sample_top_k: int
    num_workers: int
    prefetch_factor: int
    persistent_workers: bool
    seed: int


@dataclass(frozen=True)
class PreviewSettings:
    batches: int
    batch_size: int
    max_tokenize_rows: int


@dataclass(frozen=True)
class TestSettings:
    batches: int


@dataclass(frozen=True)
class InferSettings:
    source_model: Path
    prompt: str
    max_new_tokens: int
    temperature: float
    top_k: int
    seed: int
    core_loops: tuple[int, ...]


@dataclass(frozen=True)
class Config:
    hf_cache: Path
    model: ModelSettings
    data: DataSettings
    train: TrainSettings
    preview: PreviewSettings
    test: TestSettings
    infer: InferSettings


def _resolve(path: Path, base: Path) -> Path:
    return path if path.is_absolute() else (base / path).resolve()


def apply_hf_cache(path: Path) -> Path:
    cache = path.resolve()
    hub_cache = cache / "hub"
    datasets_cache = cache / "datasets"
    cache.mkdir(parents=True, exist_ok=True)
    hub_cache.mkdir(parents=True, exist_ok=True)
    datasets_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    return cache


def ensure_hf_cache(config_path: Path | None = None) -> Path | None:
    if os.environ.get("HF_DATASETS_CACHE"):
        return Path(os.environ["HF_DATASETS_CACHE"])
    path = config_path or CONFIG_PATH
    if not path.is_file():
        return None
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    hf_raw = raw.get("hf_cache")
    if hf_raw is None or not str(hf_raw).strip():
        return None
    return apply_hf_cache(_resolve(Path(str(hf_raw).strip()), path.parent))


def load_dotenv(*search_dirs: Path) -> None:
    """Load HF_TOKEN from the first .env found (does not log values)."""
    for directory in search_dirs:
        env_path = directory / ".env"
        if not env_path.is_file():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value
        break
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        os.environ.setdefault("HF_TOKEN", token)
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token)


def _parse_loops_train_pair(raw: Any, *, label: str, path: str) -> tuple[int, int]:
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError(f"{path} must be [min, max] inclusive loop counts")
    lo, hi = int(raw[0]), int(raw[1])
    if lo < 1 or hi < lo:
        raise ValueError(f"{path} requires 1 <= min <= max")
    return lo, hi


def _parse_layer_segment(raw: Any, *, label: str, key: str, default_layers: int) -> LayerSegment:
    if raw is None:
        return LayerSegment(layers=default_layers)
    if not isinstance(raw, dict):
        raise ValueError(f"models.{label}.{key} must be an object with layers")
    layers = int(raw["layers"])
    if layers < 1:
        raise ValueError(f"models.{label}.{key}.layers must be >= 1")
    return LayerSegment(layers=layers)


def _parse_moe_settings(raw: Any, *, label: str) -> MoESettings:
    """Dense FFN when moe is omitted or num_experts <= 1."""
    if raw is None:
        return MoESettings(num_experts=1, top_k=1, num_routers=1, aux_loss_coef=0.0)
    if not isinstance(raw, dict):
        raise ValueError(f"models.{label}.moe must be a mapping")
    num_experts = int(raw.get("num_experts", 1))
    top_k = int(raw.get("top_k", min(2, num_experts)))
    num_routers = int(raw.get("num_routers", 1))
    aux_loss_coef = float(raw.get("aux_loss_coef", 0.01))
    if num_experts < 1:
        raise ValueError(f"models.{label}.moe.num_experts must be >= 1")
    if top_k < 1 or top_k > num_experts:
        raise ValueError(f"models.{label}.moe.top_k must be in [1, num_experts]")
    if num_routers < 1:
        raise ValueError(f"models.{label}.moe.num_routers must be >= 1")
    if aux_loss_coef < 0.0:
        raise ValueError(f"models.{label}.moe.aux_loss_coef must be >= 0")
    return MoESettings(
        num_experts=num_experts,
        top_k=top_k,
        num_routers=num_routers,
        aux_loss_coef=aux_loss_coef,
    )


def _parse_core_specs(raw: Any, *, label: str) -> tuple[CoreSpec, ...]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"models.{label}.cores must be a non-empty list of core specs")
    specs: list[CoreSpec] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"models.{label}.cores[{idx}] must be an object with layers and loops_train")
        layers = int(item["layers"])
        if layers < 1:
            raise ValueError(f"models.{label}.cores[{idx}].layers must be >= 1")
        loops = _parse_loops_train_pair(
            item.get("loops_train", [2, 6]),
            label=label,
            path=f"models.{label}.cores[{idx}].loops_train",
        )
        num_routers_raw = item.get("num_routers")
        num_routers = int(num_routers_raw) if num_routers_raw is not None else None
        if num_routers is not None and num_routers < 1:
            raise ValueError(f"models.{label}.cores[{idx}].num_routers must be >= 1")
        specs.append(CoreSpec(layers=layers, loops_train=loops, num_routers=num_routers))
    return tuple(specs)


def _stack_uses_hierarchy(raw: dict[str, Any]) -> bool:
    cores_raw = raw.get("cores")
    return "prelude" in raw or (
        isinstance(cores_raw, list) and len(cores_raw) > 0 and isinstance(cores_raw[0], dict) and "layers" in cores_raw[0]
    )


def _parse_stack_legacy_flat(label: str, raw: dict[str, Any]) -> tuple[LayerSegment, tuple[CoreSpec, ...], LayerSegment]:
    """Old flat keys: prelude_layers, n_cores, core_layers, core_loops_train, coda_layers."""
    prelude = LayerSegment(layers=int(raw.get("prelude_layers", 2)))
    n_cores = int(raw.get("n_cores", 2))
    core_layers = int(raw.get("core_layers", 3))
    loops_raw = raw.get("core_loops_train", [[2, 6]])
    if isinstance(loops_raw, list) and len(loops_raw) == 2 and all(isinstance(x, int) for x in loops_raw):
        loop_pairs = [(int(loops_raw[0]), int(loops_raw[1]))] * n_cores
    else:
        loop_pairs = []
        for row in loops_raw or []:
            loop_pairs.append(
                _parse_loops_train_pair(row, label=label, path=f"models.{label}.core_loops_train[]")
            )
        if len(loop_pairs) == 1 and n_cores > 1:
            loop_pairs = loop_pairs * n_cores
        if len(loop_pairs) != n_cores:
            raise ValueError(f"models.{label}.core_loops_train length must match n_cores ({n_cores})")
    cores = tuple(CoreSpec(layers=core_layers, loops_train=pair) for pair in loop_pairs)
    coda = LayerSegment(layers=int(raw.get("coda_layers", 2)))
    return prelude, cores, coda


def _deep_merge_mapping(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge_mapping(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def model_defaults_raw(models_block: dict[str, Any]) -> dict[str, Any]:
    raw = models_block.get(MODEL_DEFAULTS_KEY, {})
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"models.{MODEL_DEFAULTS_KEY} must be a mapping")
    return raw


def list_model_preset_names(models_block: dict[str, Any]) -> list[str]:
    return sorted(
        str(key).strip().lower()
        for key in models_block
        if str(key).strip().lower() != MODEL_DEFAULTS_KEY and isinstance(models_block[key], dict)
    )


def merged_model_preset_raw(models_block: dict[str, Any], preset_name: str) -> dict[str, Any]:
    key = preset_name.strip().lower()
    try:
        preset_raw = models_block[key]
    except KeyError as exc:
        known = ", ".join(list_model_preset_names(models_block))
        raise ValueError(f"models.{key!r} not found ({known})") from exc
    if not isinstance(preset_raw, dict):
        raise ValueError(f"models.{key} must be a mapping")
    defaults = model_defaults_raw(models_block)
    if not defaults:
        return copy.deepcopy(preset_raw)
    return _deep_merge_mapping(defaults, preset_raw)


def parse_model_presets(models_block: dict[str, Any]) -> dict[str, ModelSettings]:
    return {
        name: _parse_model_preset(name, merged_model_preset_raw(models_block, name))
        for name in list_model_preset_names(models_block)
    }


def default_infer_core_loops(model: ModelSettings) -> tuple[int, ...]:
    return tuple((lo + hi) // 2 for lo, hi in (c.loops_train for c in model.cores))


def resolve_infer_core_loops(
    infer_raw: dict[str, Any],
    preset_name: str,
    model: ModelSettings,
) -> tuple[int, ...]:
    """Resolve infer.core_loops for a named preset (dict per preset, or legacy flat list)."""
    loops_raw = infer_raw.get("core_loops")
    preset_key = preset_name.strip().lower()

    if isinstance(loops_raw, dict):
        if preset_key not in loops_raw:
            return default_infer_core_loops(model)
        selected = loops_raw[preset_key]
        if isinstance(selected, int):
            infer_core_loops = (int(selected),) * model.n_cores
        else:
            infer_core_loops = tuple(int(x) for x in selected)
    elif loops_raw is None:
        return default_infer_core_loops(model)
    elif isinstance(loops_raw, int):
        infer_core_loops = (int(loops_raw),) * model.n_cores
    else:
        infer_core_loops = tuple(int(x) for x in loops_raw)

    if len(infer_core_loops) != model.n_cores:
        raise ValueError(
            f"infer.core_loops for {preset_key!r} length {len(infer_core_loops)} "
            f"!= model n_cores {model.n_cores}"
        )
    if any(k < 1 for k in infer_core_loops):
        raise ValueError("infer.core_loops values must be >= 1")
    return infer_core_loops


def infer_core_loops_from_checkpoint_or_config(
    *,
    payload: dict[str, Any],
    n_cores: int,
    preset_loops: tuple[int, ...],
) -> tuple[int, ...]:
    raw = payload.get("infer_core_loops")
    if isinstance(raw, (list, tuple)) and len(raw) == n_cores:
        return tuple(int(x) for x in raw)
    if len(preset_loops) == n_cores:
        return preset_loops
    raise ValueError(
        f"need {n_cores} infer core loops (checkpoint infer_core_loops or infer.core_loops.<preset>)"
    )


def _parse_model_preset(label: str, raw: dict[str, Any]) -> ModelSettings:
    vocab_size = int(raw.get("vocab_size", GPT2_VOCAB_SIZE))
    if vocab_size != GPT2_VOCAB_SIZE:
        raise ValueError(f"models.{label}.vocab_size must be {GPT2_VOCAB_SIZE} for gpt2 tokenizer")
    d_model = int(raw["d_model"])
    if "n_layer" in raw and not _stack_uses_hierarchy(raw) and "prelude_layers" not in raw:
        raise ValueError(
            f"models.{label}: n_layer is deprecated; use prelude / cores / coda hierarchy (see README)"
        )
    if _stack_uses_hierarchy(raw):
        prelude = _parse_layer_segment(raw.get("prelude"), label=label, key="prelude", default_layers=2)
        cores = _parse_core_specs(raw["cores"], label=label)
        coda = _parse_layer_segment(raw.get("coda"), label=label, key="coda", default_layers=2)
    else:
        prelude, cores, coda = _parse_stack_legacy_flat(label, raw)
    n_head = int(raw["n_head"])
    d_ff = int(raw["d_ff"])
    if "seq_len" in raw:
        seq_len = int(raw["seq_len"])
    elif "block_size" in raw:
        seq_len = int(raw["block_size"])
    else:
        raise ValueError(f"models.{label}.seq_len is required")
    if d_model < 8 or not cores or n_head < 1 or d_ff < 1 or seq_len < 2:
        raise ValueError(f"models.{label} has invalid shape hyperparameters")
    if d_model % n_head != 0:
        raise ValueError(f"models.{label}.d_model must divide n_head")
    dropout = float(raw.get("dropout", 0.0))
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"models.{label}.dropout must be in [0, 1)")
    norm = str(raw.get("norm", "rms")).strip().lower()
    if norm not in ("rms", "layer"):
        raise ValueError(f"models.{label}.norm must be rms or layer")
    pos_encoding = str(raw.get("pos_encoding", "rope")).strip().lower()
    if pos_encoding not in ("rope", "learned"):
        raise ValueError(f"models.{label}.pos_encoding must be rope or learned")
    init_std = float(raw.get("init_std", 0.02))
    moe = _parse_moe_settings(raw.get("moe"), label=label)
    return ModelSettings(
        name=label,
        vocab_size=vocab_size,
        d_model=d_model,
        prelude=prelude,
        cores=cores,
        coda=coda,
        n_head=n_head,
        d_ff=d_ff,
        seq_len=seq_len,
        bias=bool(raw.get("bias", False)),
        dropout=dropout,
        norm=norm,
        pos_encoding=pos_encoding,
        rope_theta=float(raw.get("rope_theta", 10000.0)),
        init_std=init_std,
        moe=moe,
    )


def _resolve_active_model(raw: dict[str, Any]) -> ModelSettings:
    models_raw = raw.get("models")
    if not isinstance(models_raw, dict) or not models_raw:
        raise ValueError("models is required with at least one preset (e.g. tiny)")
    presets = parse_model_presets(models_raw)
    if not presets:
        raise ValueError("models must define at least one preset besides defaults")
    use = str(raw.get("model") or "").strip().lower()
    if not use:
        raise ValueError("model is required (preset name)")
    try:
        return presets[use]
    except KeyError as exc:
        known = ", ".join(sorted(presets))
        raise ValueError(f"model={use!r} not in models ({known})") from exc


def load_config(path: Path | None = None) -> Config:
    config_path = path or CONFIG_PATH
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    base = config_path.parent
    model = _resolve_active_model(raw)
    data_raw = raw["data"]
    train_raw = raw["train"]
    preview_raw = raw.get("preview") or {}
    test_raw = raw.get("test") or {}
    infer_raw = raw.get("infer") or {}

    hf_cache = apply_hf_cache(_resolve(Path(str(raw.get("hf_cache") or "hf_cache")), base))

    max_train = data_raw.get("max_train_rows")
    max_val = data_raw.get("max_val_rows")

    dataset = str(data_raw.get("dataset") or "roneneldan/TinyStories").strip()
    if not dataset:
        raise ValueError("data.dataset is required")
    data_source = str(data_raw.get("source") or "auto").strip().lower()
    if data_source not in ("auto", "local", "hub"):
        raise ValueError("data.source must be auto, local, or hub")

    betas_raw = train_raw.get("betas", [0.9, 0.95])
    if not isinstance(betas_raw, list) or len(betas_raw) != 2:
        raise ValueError("train.betas must be a list of two floats")
    lr_schedule = str(train_raw.get("lr_schedule", "cosine")).strip().lower()
    if lr_schedule not in ("cosine", "constant"):
        raise ValueError("train.lr_schedule must be cosine or constant")
    dtype = str(train_raw.get("dtype", "fp32")).strip().lower()
    if dtype not in ("fp32", "fp16"):
        raise ValueError("train.dtype must be fp32 or fp16")

    steps = int(train_raw["steps"])
    if steps < 1:
        raise ValueError("train.steps must be >= 1")
    accum = int(train_raw.get("gradient_accumulation", 1))
    if accum < 1:
        raise ValueError("train.gradient_accumulation must be >= 1")
    num_workers = int(train_raw.get("num_workers", 4))
    if num_workers < 0:
        raise ValueError("train.num_workers must be >= 0")
    prefetch_factor = int(train_raw.get("prefetch_factor", 2))
    if num_workers > 0 and prefetch_factor < 1:
        raise ValueError("train.prefetch_factor must be >= 1 when num_workers > 0")
    persistent_workers = bool(train_raw.get("persistent_workers", num_workers > 0))
    if persistent_workers and num_workers < 1:
        raise ValueError("train.persistent_workers requires num_workers >= 1")

    session_dir = _resolve(Path(str(train_raw["session_dir"])), base)

    log_dir_raw = train_raw.get("log_dir")
    log_dir: Path | None
    if log_dir_raw is None or not str(log_dir_raw).strip():
        log_dir = None
    else:
        rel_log = Path(str(log_dir_raw).strip())
        if rel_log.is_absolute():
            raise ValueError("train.log_dir must be relative to train.session_dir")
        log_dir = (session_dir / rel_log).resolve()

    infer_source = str(infer_raw.get("source_model") or "training_session/last.pt").strip()
    infer_prompt = str(infer_raw.get("prompt") or "Once upon a time").strip()
    if not infer_prompt:
        raise ValueError("infer.prompt must not be empty")
    infer_tokens = int(infer_raw.get("max_new_tokens", 128))
    if infer_tokens < 1:
        raise ValueError("infer.max_new_tokens must be >= 1")
    infer_core_loops = resolve_infer_core_loops(infer_raw, model.name, model)

    return Config(
        hf_cache=hf_cache,
        model=model,
        data=DataSettings(
            dataset=dataset,
            source=data_source,
            text_column=str(data_raw.get("text_column") or "text").strip(),
            train_split=str(data_raw.get("train_split") or "train").strip(),
            val_split=str(data_raw.get("val_split") or "validation").strip(),
            tokenizer=str(data_raw.get("tokenizer") or "gpt2").strip(),
            tokenizer_model_max_length=int(data_raw.get("tokenizer_model_max_length", 1_000_000)),
            streaming=bool(data_raw.get("streaming", False)),
            max_train_rows=int(max_train) if max_train is not None else None,
            max_val_rows=int(max_val) if max_val is not None else None,
            seed=int(data_raw.get("seed", 42)),
        ),
        train=TrainSettings(
            session_dir=session_dir,
            log_dir=log_dir,
            steps=steps,
            batch_size=int(train_raw["batch_size"]),
            gradient_accumulation=accum,
            learning_rate=float(train_raw["learning_rate"]),
            min_learning_rate=float(train_raw.get("min_learning_rate", 0.0)),
            warmup_steps=int(train_raw.get("warmup_steps", 0)),
            lr_schedule=lr_schedule,
            weight_decay=float(train_raw.get("weight_decay", 0.0)),
            decay_embeddings=bool(train_raw.get("decay_embeddings", False)),
            betas=(float(betas_raw[0]), float(betas_raw[1])),
            eps=float(train_raw.get("eps", 1e-8)),
            max_grad_norm=float(train_raw.get("max_grad_norm", 1.0)),
            dtype=dtype,
            init_checkpoint=(
                _resolve(Path(str(init_raw).strip()), base)
                if (init_raw := train_raw.get("init_checkpoint")) and str(init_raw).strip()
                else None
            ),
            resume=bool(train_raw.get("resume", True)),
            save_steps=int(train_raw.get("save_steps", 200)),
            eval_steps=int(train_raw.get("eval_steps", 100)),
            eval_batches=int(train_raw.get("eval_batches", 20)),
            sample_steps=int(train_raw.get("sample_steps", 200)),
            sample_prompt=str(train_raw.get("sample_prompt") or "Once upon a time"),
            sample_tokens=int(train_raw.get("sample_tokens", 64)),
            sample_temperature=float(train_raw.get("sample_temperature", 0.8)),
            sample_top_k=int(train_raw.get("sample_top_k", 40)),
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            seed=int(train_raw.get("seed", 42)),
        ),
        preview=PreviewSettings(
            batches=int(preview_raw.get("batches", 2)),
            batch_size=int(preview_raw.get("batch_size", 4)),
            max_tokenize_rows=int(preview_raw.get("max_tokenize_rows", 500)),
        ),
        test=TestSettings(
            batches=int(test_raw.get("batches", 50)),
        ),
        infer=InferSettings(
            source_model=_resolve(Path(infer_source), base),
            prompt=infer_prompt,
            max_new_tokens=infer_tokens,
            temperature=float(infer_raw.get("temperature", 0.8)),
            top_k=int(infer_raw.get("top_k", 40)),
            seed=int(infer_raw.get("seed", 0)),
            core_loops=infer_core_loops,
        ),
    )