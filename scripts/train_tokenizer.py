from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator

from datasets import IterableDataset
from tokenizers import SentencePieceUnigramTokenizer
from transformers import PreTrainedTokenizerFast
from tqdm.auto import tqdm

from data import load_pile_wikipedia


def iter_text(ds, text_key: str = "text", max_examples: int = 100_000) -> Iterator[str]:
    n = 0
    for ex in ds:
        if n >= max_examples:
            break
        t = ex.get(text_key, None)
        if isinstance(t, str) and t.strip():
            yield t
            n += 1


def main() -> None:
    p = argparse.ArgumentParser(description="Train a SentencePiece Unigram tokenizer on the Pile Wikipedia subset.")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--vocab_size", type=int, default=32000)
    p.add_argument("--max_examples", type=int, default=200_000, help="How many dataset rows to sample for tokenizer training.")
    p.add_argument("--streaming", action="store_true", help="Use streaming=True when loading the dataset.")
    p.add_argument("--dataset_name", type=str, default="EleutherAI/pile")
    p.add_argument("--subset_preferred", type=str, default="Wikipedia (en)")
    p.add_argument("--split", type=str, default="train")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    text_path = out / "tokenizer_corpus.txt"

    ds, used_config = load_pile_wikipedia(
        dataset_name=args.dataset_name,
        subset_preferred=args.subset_preferred,
        split=args.split,
        streaming=bool(args.streaming),
    )

    if isinstance(ds, IterableDataset):
        ds = ds.shuffle(buffer_size=10_000, seed=args.seed)

    with open(text_path, "w", encoding="utf-8") as f:
        for t in tqdm(iter_text(ds, max_examples=args.max_examples), total=args.max_examples, desc="Writing corpus"):
            f.write(t.replace("\n", " ") + "\n")

    special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]
    sp = SentencePieceUnigramTokenizer()
    sp.train(
        files=[str(text_path)],
        vocab_size=int(args.vocab_size),
        special_tokens=special_tokens,
        unk_token="<unk>",
    )

    tokenizer_json = out / "tokenizer.json"
    sp.save(str(tokenizer_json))

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_json),
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    hf_tok.save_pretrained(str(out))

    print(f"Trained tokenizer on config='{used_config}' and saved to: {out}")
    print("Quick test (first 20 ids):", hf_tok("Hello world!", add_special_tokens=True)["input_ids"][:20])


if __name__ == "__main__":
    main()
