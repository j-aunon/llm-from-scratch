# GPT From Scratch (Pile Wikipedia) — single GPU

Minimal but production-grade training loop for a small decoder-only Transformer (GPT2-style) from **random init** on **The Pile (Wikipedia subset)** using:

- PyTorch
- Hugging Face `transformers` + `datasets`
- `accelerate` (single-GPU now, scalable later)
- fp16 mixed precision + gradient checkpointing + gradient accumulation

Target GPU: **NVIDIA RTX 3060 12GB**.

## 0) Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## 1) Dataset quick test (exact required pattern)

This is the exact pattern requested. If `"Wikipedia (en)"` is not a valid config name on your machine, see the next section.

```bash
python - <<'PY'
from datasets import load_dataset
dataset = load_dataset("EleutherAI/pile", "Wikipedia (en)", split="train")
print(dataset[0]["text"])
PY
```

### If `"Wikipedia (en)"` is not a valid config

List available configs and pick the closest Wikipedia English one:

```bash
python - <<'PY'
from datasets import get_dataset_config_names
print(get_dataset_config_names("EleutherAI/pile"))
PY
```

The training code (`data.py`) automatically:

1) tries `"Wikipedia (en)"` first
2) if it fails, detects configs and picks the closest Wikipedia English config

## 2) (Optional) Train a tokenizer from scratch

Default training uses `gpt2` tokenizer for simplicity. To train a SentencePiece Unigram tokenizer (fast HF tokenizer saved to disk):

```bash
python scripts/train_tokenizer.py \
  --output_dir tokenizers/sp32k_wiki \
  --vocab_size 32000 \
  --max_examples 200000 \
  --streaming
```

Then, update `configs/train_small_3060.yaml`:

```yaml
tokenizer:
  type: sp_unigram
  name_or_path: tokenizers/sp32k_wiki
```

## 3) Accelerate config

Single GPU fp16:

```bash
accelerate config
```

Choose:
- compute environment: local machine
- distributed: no (single GPU)
- mixed precision: fp16

## 4) Train (recommended RTX 3060 defaults)

Streaming mode is the default in `configs/train_small_3060.yaml` to avoid large disk/RAM usage.

```bash
accelerate launch train.py --config configs/train_small_3060.yaml
```

Logs:
- TensorBoard: `runs/gpt_wiki_small/tb`

```bash
tensorboard --logdir runs/gpt_wiki_small/tb
```

### VRAM knobs (if you OOM)

In `configs/train_small_3060.yaml`:
- Reduce `data.block_size`: 256 → 128 (biggest win)
- Reduce `train.micro_batch_size`: 2 → 1
- Keep `train.gradient_checkpointing: true`
- Increase `train.grad_accum_steps` to keep the effective batch size similar

## 5) Resume from checkpoint

```bash
accelerate launch train.py \
  --config configs/train_small_3060.yaml \
  --resume_from runs/gpt_wiki_small/checkpoints/step_0000500
```

## 6) Generate text

From the final model:

```bash
python scripts/generate.py --checkpoint runs/gpt_wiki_small/final --prompt "The history of"
```

Or from a checkpoint:

```bash
python scripts/generate.py --checkpoint runs/gpt_wiki_small/checkpoints/step_0000500 --prompt "In the future,"
```

## (Optional) Prepare a small tokenized dataset on disk

This is useful for debugging / quick iterations. It reads up to `--max_examples` raw rows, packs them into blocks, and saves a small dataset you can load via `datasets.load_from_disk(...)`.

```bash
python scripts/prepare_data.py \
  --output_dir data/wiki_blocks_256 \
  --tokenizer gpt2 \
  --block_size 256 \
  --max_examples 200000 \
  --streaming
```

Then set in `configs/train_small_3060.yaml`:

```yaml
data:
  prepared_path: data/wiki_blocks_256
```

