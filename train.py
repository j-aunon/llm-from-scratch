from __future__ import annotations

import argparse
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict

import torch
import yaml
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from datasets import Dataset, IterableDataset
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    GPT2Config,
    GPT2LMHeadModel,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from data import (
    CausalLMCollator,
    PackedTextIterableDataset,
    estimate_vram_notes,
    load_pile_wikipedia,
    load_prepared_dataset,
    make_eval_from_streaming,
)


logger = get_logger(__name__)


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config at {path} must be a YAML mapping at top-level.")
    return data


def _maybe_keep_last_n_checkpoints(checkpoints_dir: Path, keep_last_n: int) -> None:
    if keep_last_n <= 0:
        return
    if not checkpoints_dir.exists():
        return
    ckpts = sorted([p for p in checkpoints_dir.iterdir() if p.is_dir() and p.name.startswith("step_")])
    if len(ckpts) <= keep_last_n:
        return
    for p in ckpts[: len(ckpts) - keep_last_n]:
        shutil.rmtree(p, ignore_errors=True)


def _load_tokenizer(tokenizer_cfg: Dict[str, Any]):
    ttype = tokenizer_cfg.get("type", "hf")
    name_or_path = tokenizer_cfg.get("name_or_path", "gpt2")

    if ttype == "hf":
        tok = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return tok

    if ttype == "sp_unigram":
        tok = AutoTokenizer.from_pretrained(name_or_path, use_fast=True)
        if tok.pad_token is None:
            # Our SentencePieceUnigramTokenizer saves <pad>.
            tok.pad_token = "<pad>"
        return tok

    raise ValueError(f'Unknown tokenizer.type="{ttype}". Expected one of: ["hf", "sp_unigram"]')


def _build_model(model_cfg: Dict[str, Any], vocab_size: int, block_size: int):
    cfg = GPT2Config(
        vocab_size=vocab_size,
        n_positions=block_size,
        n_ctx=block_size,
        n_embd=int(model_cfg["n_embd"]),
        n_layer=int(model_cfg["n_layer"]),
        n_head=int(model_cfg["n_head"]),
        resid_pdrop=float(model_cfg.get("resid_pdrop", 0.1)),
        embd_pdrop=float(model_cfg.get("embd_pdrop", 0.1)),
        attn_pdrop=float(model_cfg.get("attn_pdrop", 0.1)),
        tie_word_embeddings=True,
        use_cache=False,
    )
    model = GPT2LMHeadModel(cfg)
    return model


def _make_optimizer(model: torch.nn.Module, train_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    decay = train_cfg.get("weight_decay", 0.0)
    no_decay = {"bias", "ln_1.weight", "ln_2.weight", "ln_f.weight", "LayerNorm.weight"}

    params_decay = []
    params_nodecay = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(nd in n for nd in no_decay):
            params_nodecay.append(p)
        else:
            params_decay.append(p)

    groups = [
        {"params": params_decay, "weight_decay": decay},
        {"params": params_nodecay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=float(train_cfg["lr"]),
        betas=(float(train_cfg.get("adam_beta1", 0.9)), float(train_cfg.get("adam_beta2", 0.95))),
        eps=float(train_cfg.get("adam_eps", 1e-8)),
    )


def _make_scheduler(optimizer: torch.optim.Optimizer, train_cfg: Dict[str, Any]):
    warmup = int(train_cfg.get("warmup_steps", 0))
    max_steps = int(train_cfg["max_steps"])
    kind = str(train_cfg.get("lr_scheduler", "cosine")).lower()
    if kind == "cosine":
        return get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=max_steps)
    if kind == "linear":
        return get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=max_steps)
    raise ValueError(f'Unknown lr_scheduler="{kind}". Expected "cosine" or "linear".')


@torch.no_grad()
def _evaluate(
    accelerator: Accelerator,
    model: torch.nn.Module,
    eval_loader: DataLoader,
    max_batches: int,
) -> Dict[str, float]:
    model.eval()
    losses = []
    for i, batch in enumerate(eval_loader):
        if i >= max_batches:
            break
        out = model(**batch)
        loss = out.loss
        losses.append(accelerator.gather_for_metrics(loss.repeat(batch["input_ids"].shape[0])))

    if not losses:
        return {"eval_loss": float("nan"), "eval_ppl": float("nan")}

    losses_t = torch.cat(losses)
    eval_loss = losses_t.mean().item()
    eval_ppl = math.exp(min(eval_loss, 20))
    return {"eval_loss": eval_loss, "eval_ppl": eval_ppl}


@torch.no_grad()
def _sample_generate(
    accelerator: Accelerator,
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(accelerator.device) for k, v in inputs.items()}
    generated = accelerator.unwrap_model(model).generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(generated[0], skip_special_tokens=True)
    return text


def main() -> None:
    p = argparse.ArgumentParser(description="Train a small GPT-style LM from scratch on the Pile Wikipedia subset.")
    p.add_argument("--config", type=str, default="configs/train_small_3060.yaml")
    p.add_argument("--output_dir", type=str, default=None, help="Override train.output_dir in the config.")
    p.add_argument("--resume_from", type=str, default=None, help="Checkpoint dir produced by this script.")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    tokenizer_cfg = cfg["tokenizer"]

    output_dir = Path(args.output_dir or train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=int(train_cfg["grad_accum_steps"]),
        mixed_precision=str(train_cfg.get("mixed_precision", "no")),
        log_with="tensorboard",
        project_dir=str(output_dir),
    )

    if accelerator.is_main_process:
        with open(output_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

    accelerator.wait_for_everyone()

    seed = int(cfg.get("seed", 1337))
    set_seed(seed)

    tokenizer = _load_tokenizer(tokenizer_cfg)
    vocab_size = len(tokenizer)
    block_size = int(data_cfg["block_size"])

    if accelerator.is_main_process:
        logger.info(estimate_vram_notes(block_size, int(model_cfg["n_layer"]), int(model_cfg["n_embd"]), int(train_cfg["micro_batch_size"])))

    prepared_path = data_cfg.get("prepared_path", None)
    if prepared_path:
        raw_train = load_prepared_dataset(prepared_path)
        raw_eval = None
    else:
        raw, used_config = load_pile_wikipedia(
            dataset_name=str(data_cfg.get("dataset_name", "EleutherAI/pile")),
            subset_preferred=str(data_cfg.get("subset_preferred", "Wikipedia (en)")),
            split=str(data_cfg.get("split", "train")),
            streaming=bool(data_cfg.get("streaming", False)),
        )
        if accelerator.is_main_process:
            logger.info(f'Loaded dataset "{data_cfg.get("dataset_name")}" config "{used_config}" split "{data_cfg.get("split")}" (streaming={bool(data_cfg.get("streaming", False))}).')

        if isinstance(raw, IterableDataset):
            raw_train, raw_eval = make_eval_from_streaming(raw, int(data_cfg.get("val_num_examples", 5000)), seed=seed)
        else:
            # Map-style dataset: deterministic split via train_test_split
            split = raw.train_test_split(test_size=0.005, seed=seed, shuffle=True)
            raw_train, raw_eval = split["train"], split["test"]

    collator = CausalLMCollator(pad_token_id=int(tokenizer.pad_token_id))

    if isinstance(raw_train, Dataset):
        # Prepared / map-style: expects already packed into blocks with input_ids/labels.
        train_loader = DataLoader(
            raw_train,
            batch_size=int(train_cfg["micro_batch_size"]),
            shuffle=True,
            num_workers=int(data_cfg.get("num_workers", 0)),
            collate_fn=collator,
            pin_memory=True,
        )
        eval_loader = None
        if raw_eval is not None:
            eval_loader = DataLoader(
                raw_eval,
                batch_size=int(train_cfg["micro_batch_size"]),
                shuffle=False,
                num_workers=int(data_cfg.get("num_workers", 0)),
                collate_fn=collator,
                pin_memory=True,
            )
    else:
        # Streaming: tokenize+pack on the fly.
        if int(data_cfg.get("shuffle_buffer", 0)) > 0:
            raw_train = raw_train.shuffle(buffer_size=int(data_cfg["shuffle_buffer"]), seed=seed)

        train_ds = PackedTextIterableDataset(
            dataset=raw_train,
            tokenizer=tokenizer,
            block_size=block_size,
            add_bos=False,
            bos_token_id=tokenizer.bos_token_id,
        )
        val_ds = PackedTextIterableDataset(
            dataset=raw_eval,
            tokenizer=tokenizer,
            block_size=block_size,
            add_bos=False,
            bos_token_id=tokenizer.bos_token_id,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=int(train_cfg["micro_batch_size"]),
            num_workers=int(data_cfg.get("num_workers", 0)),
            collate_fn=collator,
            pin_memory=True,
        )
        eval_loader = DataLoader(
            val_ds,
            batch_size=int(train_cfg["micro_batch_size"]),
            num_workers=int(data_cfg.get("num_workers", 0)),
            collate_fn=collator,
            pin_memory=True,
        )

    model = _build_model(model_cfg, vocab_size=vocab_size, block_size=block_size)
    if bool(train_cfg.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    optimizer = _make_optimizer(model, train_cfg)
    scheduler = _make_scheduler(optimizer, train_cfg)

    model, optimizer, train_loader, scheduler = accelerator.prepare(model, optimizer, train_loader, scheduler)
    if eval_loader is not None:
        eval_loader = accelerator.prepare(eval_loader)

    tb_writer = None
    if accelerator.is_main_process:
        tb_writer = SummaryWriter(log_dir=str(output_dir / "tb"))

    max_steps = int(train_cfg["max_steps"])
    log_every = int(train_cfg.get("log_every_steps", 20))
    eval_every = int(train_cfg.get("eval_every_steps", 500))
    save_every = int(train_cfg.get("save_every_steps", 500))
    keep_last_n = int(train_cfg.get("keep_last_n_checkpoints", 3))

    global_step = 0
    if args.resume_from is not None:
        accelerator.load_state(args.resume_from)
        # Try to recover global_step from checkpoint folder name "step_XXXXX"
        try:
            global_step = int(Path(args.resume_from).name.split("_")[-1])
        except Exception:
            global_step = 0
        if accelerator.is_main_process:
            logger.info(f"Resumed from {args.resume_from} (global_step={global_step}).")

    model.train()
    progress = tqdm(range(global_step, max_steps), disable=not accelerator.is_local_main_process)
    running_loss = 0.0
    running_count = 0
    start_time = time.time()

    train_iter = iter(train_loader)
    while global_step < max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        with accelerator.accumulate(model):
            out = model(**batch)
            loss = out.loss
            accelerator.backward(loss)

            if accelerator.sync_gradients:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("max_grad_norm", 1.0)))

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        step_loss = loss.detach().float().item()
        running_loss += step_loss
        running_count += 1

        if accelerator.sync_gradients:
            global_step += 1
            progress.update(1)

            if tb_writer and (global_step % log_every == 0):
                avg_loss = running_loss / max(1, running_count)
                elapsed = time.time() - start_time
                tb_writer.add_scalar("train/loss", avg_loss, global_step)
                tb_writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)
                tb_writer.add_scalar("train/tokens_per_sec", (global_step * int(train_cfg["micro_batch_size"]) * block_size) / max(1.0, elapsed), global_step)
                running_loss = 0.0
                running_count = 0

            if eval_loader is not None and (global_step % eval_every == 0):
                metrics = _evaluate(
                    accelerator,
                    model,
                    eval_loader,
                    max_batches=int(train_cfg.get("eval_max_batches", 50)),
                )
                if tb_writer:
                    tb_writer.add_scalar("eval/loss", metrics["eval_loss"], global_step)
                    tb_writer.add_scalar("eval/ppl", metrics["eval_ppl"], global_step)
                if accelerator.is_main_process:
                    logger.info(f"[step {global_step}] eval_loss={metrics['eval_loss']:.4f} ppl={metrics['eval_ppl']:.2f}")
                model.train()

            if (global_step % int(train_cfg.get("sample_every_steps", 500)) == 0) and accelerator.is_main_process:
                sample = _sample_generate(
                    accelerator,
                    model,
                    tokenizer,
                    prompt=str(train_cfg.get("sample_prompt", "The history of")),
                    max_new_tokens=int(train_cfg.get("sample_max_new_tokens", 80)),
                    temperature=float(train_cfg.get("sample_temperature", 0.9)),
                    top_p=float(train_cfg.get("sample_top_p", 0.95)),
                )
                logger.info(f"[step {global_step}] sample:\n{sample}")
                if tb_writer:
                    tb_writer.add_text("sample", sample, global_step)

            if global_step % save_every == 0:
                ckpt_dir = output_dir / "checkpoints" / f"step_{global_step:07d}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                accelerator.save_state(str(ckpt_dir))
                if accelerator.is_main_process:
                    unwrap = accelerator.unwrap_model(model)
                    unwrap.save_pretrained(str(ckpt_dir), safe_serialization=True)
                    tokenizer.save_pretrained(str(ckpt_dir))
                    _maybe_keep_last_n_checkpoints(output_dir / "checkpoints", keep_last_n=keep_last_n)
                    logger.info(f"Saved checkpoint: {ckpt_dir}")

    if accelerator.is_main_process:
        final_dir = output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        unwrap = accelerator.unwrap_model(model)
        unwrap.save_pretrained(str(final_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(final_dir))
        logger.info(f"Saved final model+tokenizer to: {final_dir}")

    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
