"""TinyStories + GPT-2 tokenizer: encode on the fly during training (CPU workers)."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from tqdm.auto import tqdm

from config import GPT2_VOCAB_SIZE, ensure_hf_cache, load_dotenv
from config import Config as FullConfig

_PACKAGE_DIR = Path(__file__).resolve().parent

# Registered local dataset names → JSONL under this package (like bernoulli data.dataset + source).
LOCAL_DATASETS: dict[str, Path] = {
    "test_data": _PACKAGE_DIR / "test_data" / "stories.jsonl",
}


def log(message: str) -> None:
    tqdm.write(message)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def is_local_dataset(name: str) -> bool:
    return name.strip() in LOCAL_DATASETS


def local_dataset_path(name: str) -> Path:
    key = name.strip()
    try:
        return LOCAL_DATASETS[key]
    except KeyError as exc:
        known = ", ".join(sorted(LOCAL_DATASETS))
        raise ValueError(f"dataset {name!r} is not a registered local dataset ({known})") from exc


def resolve_uses_local(cfg: FullConfig) -> bool:
    """Whether rows come from a registered local JSONL (bernoulli-style source routing)."""
    d = cfg.data
    name = d.dataset.strip()
    local = is_local_dataset(name)
    if d.source == "auto":
        return local
    if d.source == "local":
        if not local:
            known = ", ".join(sorted(LOCAL_DATASETS))
            raise ValueError(
                f"data.source is local but dataset {name!r} is not registered ({known})"
            )
        return True
    if d.source == "hub":
        if local:
            raise ValueError(f"dataset {name!r} is local-only; set source auto or local")
        return False
    raise ValueError("data.source must be auto, local, or hub")


def load_local_jsonl(path: Path, text_column: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if text_column not in row:
            raise ValueError(f"{path}:{line_no} missing column {text_column!r}")
        rows.append(row)
    if not rows:
        raise ValueError(f"local file has no rows: {path}")
    return rows


def iter_story_rows(
    cfg: FullConfig,
    *,
    split: str,
    shuffle: bool,
    epoch: int,
) -> Iterator[dict[str, Any]]:
    """Load rows from a registered local JSONL or a Hugging Face split."""
    load_dotenv(_PACKAGE_DIR)
    if resolve_uses_local(cfg):
        path = local_dataset_path(cfg.data.dataset)
        if not path.is_file():
            raise FileNotFoundError(f"local dataset file not found: {path}")
        rows = load_local_jsonl(path, cfg.data.text_column)
        if shuffle:
            rng = random.Random(cfg.data.seed + epoch)
            rng.shuffle(rows)
        yield from rows
        return

    from datasets import load_dataset

    ds = load_dataset(
        cfg.data.dataset,
        split=split,
        streaming=cfg.data.streaming,
        token=os.environ.get("HF_TOKEN"),
    )
    if shuffle:
        seed = cfg.data.seed + epoch
        if cfg.data.streaming:
            ds = ds.shuffle(buffer_size=10_000, seed=seed)
        else:
            ds = ds.shuffle(seed=seed)
    yield from ds


def local_row_count(cfg: FullConfig) -> int:
    path = local_dataset_path(cfg.data.dataset)
    return len(load_local_jsonl(path, cfg.data.text_column))


def load_tokenizer(
    name: str,
    *,
    model_max_length: int = 1_000_000,
    quiet: bool = False,
    local_files_only: bool = False,
):
    """Load a fixed pretrained tokenizer from Hugging Face (never trained in this project)."""
    ensure_hf_cache()
    from transformers import GPT2TokenizerFast

    if not quiet:
        if local_files_only:
            log(f"loading tokenizer {name!r} from local Hugging Face cache …")
        else:
            log(f"loading pretrained tokenizer {name!r} from Hugging Face …")
    tok = GPT2TokenizerFast.from_pretrained(name, local_files_only=local_files_only)
    if tok.vocab_size != GPT2_VOCAB_SIZE:
        raise ValueError(f"tokenizer vocab {tok.vocab_size} != {GPT2_VOCAB_SIZE}")
    tok.model_max_length = model_max_length
    return tok


class PackedStoryStream(IterableDataset):
    """Stream stories, encode with GPT-2, yield fixed non-overlapping (seq_len) windows."""

    def __init__(
        self,
        cfg: FullConfig,
        *,
        split: str,
        max_rows: int | None,
        shuffle: bool,
    ) -> None:
        self.cfg = cfg
        self.split = split
        self.max_rows = max_rows
        self.shuffle = shuffle
        self.seq_len = cfg.model.seq_len
        self._epoch = 0

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        self._epoch += 1
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1

        in_worker = worker is not None
        tok = load_tokenizer(
            self.cfg.data.tokenizer,
            model_max_length=self.cfg.data.tokenizer_model_max_length,
            quiet=True,
            local_files_only=in_worker,
        )
        eot = tok.eos_token_id
        if eot is None:
            eot = GPT2_VOCAB_SIZE - 1

        buffer: list[int] = []
        stories = 0
        need = self.seq_len + 1

        rows = iter_story_rows(
            self.cfg,
            split=self.split,
            shuffle=self.shuffle,
            epoch=self._epoch,
        )
        for story_idx, row in enumerate(rows):
            if story_idx % num_workers != worker_id:
                continue
            if self.max_rows is not None and stories >= self.max_rows:
                break
            stories += 1
            text = row[self.cfg.data.text_column]
            ids = tok.encode(text, add_special_tokens=False)
            ids.append(eot)
            buffer.extend(ids)
            while len(buffer) >= need:
                chunk = buffer[:need]
                buffer = buffer[need:]
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                yield x, y


_CAPACITY_SAMPLE_STORIES = 500


@dataclass(frozen=True)
class TrainCapacity:
    stories: int
    sample_stories: int
    mean_tokens_per_story: float
    est_tokens: int
    sequences: int
    micro_batches_per_pass: int
    optimizer_steps_per_pass: int


def estimate_train_capacity(cfg: FullConfig) -> TrainCapacity:
    """Estimate optimizer steps for one full pass over the train split."""
    load_dotenv(_PACKAGE_DIR)
    if resolve_uses_local(cfg):
        sample_rows = load_local_jsonl(
            local_dataset_path(cfg.data.dataset),
            cfg.data.text_column,
        )
        n_stories = len(sample_rows)
    elif cfg.data.streaming:
        if cfg.data.max_train_rows is None:
            raise ValueError(
                "data.streaming is true without max_train_rows — cannot estimate steps per pass; "
                "set data.max_train_rows or data.streaming: false"
            )
        n_stories = cfg.data.max_train_rows
        from datasets import load_dataset

        ds = load_dataset(
            cfg.data.dataset,
            split=cfg.data.train_split,
            streaming=True,
            token=os.environ.get("HF_TOKEN"),
        )
        sample_rows = []
        for i, row in enumerate(ds):
            sample_rows.append(row)
            if i + 1 >= min(_CAPACITY_SAMPLE_STORIES, n_stories):
                break
    else:
        from datasets import load_dataset

        ds = load_dataset(
            cfg.data.dataset,
            split=cfg.data.train_split,
            streaming=False,
            token=os.environ.get("HF_TOKEN"),
        )
        n_stories = len(ds)
        sample_n = min(_CAPACITY_SAMPLE_STORIES, n_stories)
        sample_rows = [ds[i] for i in range(sample_n)]

    if cfg.data.max_train_rows is not None:
        n_stories = min(n_stories, cfg.data.max_train_rows)

    tok = load_tokenizer(
        cfg.data.tokenizer,
        model_max_length=cfg.data.tokenizer_model_max_length,
        quiet=True,
    )
    eot = tok.eos_token_id or (GPT2_VOCAB_SIZE - 1)
    sample_n = len(sample_rows)
    if sample_n < 1:
        raise ValueError("train split has zero rows for capacity estimate")

    token_lens: list[int] = []
    for row in sample_rows:
        n = len(tok.encode(row[cfg.data.text_column], add_special_tokens=False)) + 1
        token_lens.append(n)
    mean_toks = sum(token_lens) / sample_n
    est_tokens = int(n_stories * mean_toks)
    window = cfg.model.seq_len + 1
    sequences = est_tokens // window
    bs = cfg.train.batch_size
    accum = cfg.train.gradient_accumulation
    micro_batches = sequences // bs
    opt_steps = micro_batches // accum

    return TrainCapacity(
        stories=n_stories,
        sample_stories=sample_n,
        mean_tokens_per_story=mean_toks,
        est_tokens=est_tokens,
        sequences=sequences,
        micro_batches_per_pass=micro_batches,
        optimizer_steps_per_pass=opt_steps,
    )


def log_train_capacity(cap: TrainCapacity, cfg: FullConfig) -> None:
    target = cfg.train.steps
    per_pass = cap.optimizer_steps_per_pass
    if per_pass > 0:
        passes = target / per_pass
        pass_note = f"config steps {target:,} ≈ {passes:.4f} full pass(es)"
    else:
        pass_note = f"config steps {target:,} (no full batches from estimate)"
    log(
        f"capacity (est. from {cap.sample_stories} stories, mean {cap.mean_tokens_per_story:.1f} tok/story): "
        f"{cap.stories:,} stories  ~{cap.est_tokens:,} tokens  "
        f"{cap.sequences:,} packed sequences (seq_len {cfg.model.seq_len})  "
        f"up to {per_pass:,} optimizer steps / full pass  "
        f"(batch {cfg.train.batch_size}  accum {cfg.train.gradient_accumulation})  "
        f"{pass_note}"
    )


class CyclingDataLoader:
    """Infinite iterator over a DataLoader."""

    def __init__(self, loader: DataLoader) -> None:
        self.loader = loader

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        while True:
            yield from self.loader


def _loader_kwargs(cfg: FullConfig, *, batch_size: int, num_workers: int) -> dict:
    kwargs: dict = {
        "batch_size": batch_size,
        "drop_last": True,
        "num_workers": num_workers,
        "pin_memory": False,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = cfg.train.prefetch_factor
        kwargs["persistent_workers"] = cfg.train.persistent_workers
    return kwargs


def build_train_loader(
    cfg: FullConfig,
    *,
    batch_size: int | None = None,
    max_train_rows: int | None = None,
) -> CyclingDataLoader:
    load_dotenv(Path(__file__).resolve().parent)
    bs = batch_size if batch_size is not None else cfg.train.batch_size
    workers = cfg.train.num_workers
    row_cap = max_train_rows if max_train_rows is not None else cfg.data.max_train_rows
    # One Hub fetch in the parent; workers load tokenizer from disk only (avoids 429 bursts).
    if workers > 0:
        load_tokenizer(
            cfg.data.tokenizer,
            model_max_length=cfg.data.tokenizer_model_max_length,
            quiet=True,
        )
    if resolve_uses_local(cfg):
        n = local_row_count(cfg)
        path = local_dataset_path(cfg.data.dataset)
        log(
            f"train loader: dataset {cfg.data.dataset!r} (local)  {path}  "
            f"{n} rows  source {cfg.data.source}  batch {bs}  workers {workers}"
        )
    else:
        log(
            f"train loader: dataset {cfg.data.dataset!r}  source {cfg.data.source}  "
            f"on-the-fly encode (CPU)  batch {bs}  workers {workers}"
            + (f"  prefetch {cfg.train.prefetch_factor}" if workers > 0 else "")
        )
    if workers > 0:
        log("encode runs in DataLoader worker processes; GPU/MPS is used only for the model")
    ds = PackedStoryStream(
        cfg,
        split=cfg.data.train_split,
        max_rows=row_cap,
        shuffle=True,
    )
    loader = DataLoader(ds, **_loader_kwargs(cfg, batch_size=bs, num_workers=workers))
    return CyclingDataLoader(loader)


def build_val_loader(cfg: FullConfig) -> DataLoader:
    ds = PackedStoryStream(
        cfg,
        split=cfg.data.val_split,
        max_rows=cfg.data.max_val_rows,
        shuffle=False,
    )
    return DataLoader(
        ds,
        **_loader_kwargs(cfg, batch_size=cfg.train.batch_size, num_workers=0),
    )


def format_batch_preview(tok, x: torch.Tensor, y: torch.Tensor) -> str:
    parts = []
    for i in range(x.shape[0]):
        parts.append(f"--- sample {i} ---")
        parts.append(f"input ids:  {x[i].tolist()[:24]}...")
        parts.append(f"target ids: {y[i].tolist()[:24]}...")
        parts.append(f"text: {tok.decode(x[i].tolist(), skip_special_tokens=False)[:300]}")
    return "\n".join(parts) + "\n"