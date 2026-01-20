from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import torch
from datasets import Dataset, IterableDataset, get_dataset_config_names, load_dataset, load_from_disk


def _normalize_config_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _pick_best_wikipedia_en_config(config_names: List[str]) -> Optional[str]:
    if not config_names:
        return None

    normalized = [(_normalize_config_name(n), n) for n in config_names]

    def score(norm: str) -> int:
        s = 0
        if "wikipedia" in norm:
            s += 10
        if " en " in f" {norm} " or norm.endswith(" en") or norm.startswith("en "):
            s += 5
        if "(en)" in norm or "en)" in norm or "(en" in norm:
            s += 3
        return s

    ranked = sorted(((score(n), original) for n, original in normalized), reverse=True)
    best_score, best_name = ranked[0]
    if best_score == 0:
        return None
    return best_name


def resolve_pile_wikipedia_config(
    dataset_name: str, preferred: str = "Wikipedia (en)"
) -> Tuple[str, List[str]]:
    """
    Returns (config_name_to_use, all_config_names).

    Tries to use the exact `preferred` name first; if that fails, selects the closest Wikipedia English config.
    """
    config_names = get_dataset_config_names(dataset_name)
    if preferred in config_names:
        return preferred, config_names

    best = _pick_best_wikipedia_en_config(config_names)
    if best is None:
        raise ValueError(
            f'Could not find a Wikipedia English subset for dataset "{dataset_name}". '
            f'Tried preferred="{preferred}". Available configs include: {config_names[:50]}'
            + (" ..." if len(config_names) > 50 else "")
        )
    return best, config_names


def load_pile_wikipedia(
    dataset_name: str = "EleutherAI/pile",
    subset_preferred: str = "Wikipedia (en)",
    split: str = "train",
    streaming: bool = False,
    revision: Optional[str] = None,
) -> Tuple[Dataset | IterableDataset, str]:
    """
    Loads the Pile Wikipedia English subset robustly.

    Requirement pattern (attempted first):
        dataset = load_dataset("EleutherAI/pile", "Wikipedia (en)", split="train")

    If that config name is invalid, this detects the available configs and picks the closest.
    """
    try:
        ds = load_dataset(dataset_name, subset_preferred, split=split, streaming=streaming, revision=revision)
        return ds, subset_preferred
    except Exception:
        config_name, _all = resolve_pile_wikipedia_config(dataset_name, preferred=subset_preferred)
        ds = load_dataset(dataset_name, config_name, split=split, streaming=streaming, revision=revision)
        return ds, config_name


def load_prepared_dataset(path: str) -> Dataset:
    ds = load_from_disk(path)
    if not isinstance(ds, Dataset):
        raise ValueError(f"Expected a map-style Dataset at {path}, got: {type(ds)}")
    required = {"input_ids", "labels"}
    missing = required - set(ds.column_names)
    if missing:
        raise ValueError(f"Prepared dataset at {path} is missing columns: {sorted(missing)}")
    return ds


class PackedTextIterableDataset(torch.utils.data.IterableDataset):
    """
    Turns a stream of {"text": ...} examples into packed fixed-length token blocks.

    - Maintains a rolling token buffer.
    - Uses add_special_tokens=False and yields contiguous token streams split into blocks.
    """

    def __init__(
        self,
        dataset: Iterable[dict],
        tokenizer,
        block_size: int,
        text_key: str = "text",
        add_bos: bool = False,
        bos_token_id: Optional[int] = None,
        max_examples: Optional[int] = None,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.text_key = text_key
        self.add_bos = add_bos
        self.bos_token_id = bos_token_id
        self.max_examples = max_examples

    def __iter__(self) -> Iterator[Dict[str, List[int]]]:
        token_buffer: List[int] = []
        seen = 0

        for ex in self.dataset:
            if self.max_examples is not None and seen >= self.max_examples:
                break
            seen += 1

            text = ex.get(self.text_key, None)
            if not isinstance(text, str) or not text.strip():
                continue

            ids = self.tokenizer(
                text,
                add_special_tokens=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )["input_ids"]

            if self.add_bos and self.bos_token_id is not None:
                ids = [self.bos_token_id] + ids

            token_buffer.extend(ids)

            while len(token_buffer) >= self.block_size + 1:
                chunk = token_buffer[: self.block_size + 1]
                token_buffer = token_buffer[self.block_size + 1 :]
                input_ids = chunk[:-1]
                labels = chunk[1:]
                yield {"input_ids": input_ids, "labels": labels}


@dataclass
class CausalLMCollator:
    pad_token_id: int

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        input_ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features]
        labels = [torch.tensor(f["labels"], dtype=torch.long) for f in features]
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
        attention_mask = (input_ids != self.pad_token_id).long()
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def make_eval_from_streaming(
    ds: IterableDataset,
    val_num_examples: int,
    seed: int,
) -> Tuple[IterableDataset, IterableDataset]:
    """
    Streaming datasets don't support a true random split without materializing.
    We make a deterministic split by taking a fixed prefix for validation, and the rest for training.
    """
    if val_num_examples <= 0:
        raise ValueError(f"val_num_examples must be > 0, got {val_num_examples}")
    val = ds.take(val_num_examples)
    train = ds.skip(val_num_examples).shuffle(buffer_size=10_000, seed=seed)
    return train, val


def estimate_vram_notes(block_size: int, n_layer: int, n_embd: int, micro_batch_size: int) -> str:
    # Very rough sanity text; avoids pretending to compute exact VRAM usage.
    activations_scale = micro_batch_size * block_size * n_layer * n_embd
    return (
        f"VRAM tips: if you OOM, reduce block_size (current {block_size}), then micro_batch_size "
        f"(current {micro_batch_size}), or enable/keep gradient checkpointing. "
        f"Relative activation scale ~ {activations_scale:,} (bigger => more VRAM)."
    )

