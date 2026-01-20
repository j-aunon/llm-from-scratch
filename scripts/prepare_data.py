from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from datasets import Dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from data import PackedTextIterableDataset, load_pile_wikipedia


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare (tokenize+pack) a small token-block dataset and save to disk.")
    p.add_argument("--output_dir", type=str, required=True, help="Where to save a datasets.load_from_disk() dataset.")
    p.add_argument("--tokenizer", type=str, default="gpt2", help="HF tokenizer name or path.")
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--max_examples", type=int, default=200_000, help="How many raw text rows to read.")
    p.add_argument("--streaming", action="store_true", help="Use streaming=True when loading the dataset.")
    p.add_argument("--dataset_name", type=str, default="EleutherAI/pile")
    p.add_argument("--subset_preferred", type=str, default="Wikipedia (en)")
    p.add_argument("--split", type=str, default="train")
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw, used_config = load_pile_wikipedia(
        dataset_name=args.dataset_name,
        subset_preferred=args.subset_preferred,
        split=args.split,
        streaming=bool(args.streaming),
    )

    packed = PackedTextIterableDataset(
        dataset=raw,
        tokenizer=tokenizer,
        block_size=int(args.block_size),
        max_examples=int(args.max_examples),
    )

    input_ids: List[List[int]] = []
    labels: List[List[int]] = []
    for ex in tqdm(packed, desc="Packing blocks"):
        input_ids.append(ex["input_ids"])
        labels.append(ex["labels"])
        if len(input_ids) >= 200_000:
            break

    ds = Dataset.from_dict({"input_ids": input_ids, "labels": labels})
    ds.save_to_disk(str(out))
    print(f"Saved prepared dataset from config='{used_config}' to: {out} (num_blocks={len(ds)})")


if __name__ == "__main__":
    main()
