"""
Training script for Multiscale Transformer experiments on TinyStories.

Usage:
    # Run all experiments (5 architectures × 2 epochs × 3 seeds)
    python train.py --mode full

    # Quick screening (1 epoch, 1 seed per architecture)
    python train.py --mode screen

    # Single model
    python train.py --arch multiscale --seed 42 --epochs 2

    # Generate samples after training
    python train.py --arch multiscale --seed 42 --generate
"""

import os
import json
import time
import argparse
import hashlib
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler

# HuggingFace for dataset + tokenizer
from datasets import load_dataset
from transformers import AutoTokenizer

from model import (
    MultiscaleTransformer, MultiscaleConfig,
    BaselineTransformer, BaselineConfig,
    LocalOnlyTransformer,
)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class TrainConfig:
    # Data
    dataset: str = "roneneldan/TinyStories"
    seq_len: int = 512
    tokenizer_name: str = "roneneldan/TinyStories-33M"  # vocab ~4096

    # Training
    batch_size: int = 64
    epochs: int = 2
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    use_amp: bool = True  # mixed precision

    # Logging
    log_interval: int = 100        # log every N steps
    eval_interval: int = 500       # evaluate every N steps
    save_interval: int = 1000      # checkpoint every N steps
    max_checkpoints: int = 3       # keep only N most recent (plus best.pt)
    eval_samples: int = 10_000     # number of tokens for eval

    # Experiment
    seed: int = 42
    output_dir: str = "experiments"
    device: str = "auto"

    def resolve_device(self):
        if self.device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
            else:
                return "cpu"
        return self.device


# =============================================================================
# Dataset
# =============================================================================

class TinyStoriesDataset(Dataset):
    """Tokenized TinyStories dataset, backed by a memory-mapped file.

    On first run, tokenizes the dataset and writes a flat uint16 binary to
    ``cache_dir``.  Subsequent runs load directly from the mmap, which is
    near-instant and uses almost no RAM.
    """

    def __init__(self, split: str, tokenizer, seq_len: int,
                 max_stories: int = None, cache_dir: str = "data_cache",
                 dataset_name: str = "roneneldan/TinyStories",
                 text_field: str = "text"):
        self.seq_len = seq_len
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)

        # Build a deterministic cache key from dataset + split + tokenizer + max_stories
        key = f"{dataset_name}_{split}_{tokenizer.name_or_path}_{max_stories}"
        tag = hashlib.md5(key.encode()).hexdigest()[:12]
        bin_file = cache_path / f"tokenized_{split}_{tag}.bin"

        if bin_file.exists():
            print(f"Loading cached tokens from {bin_file}")
            self.tokens = np.memmap(bin_file, dtype=np.uint16, mode='r')
        else:
            print(f"Loading {dataset_name} {split}...")
            ds = load_dataset(dataset_name, split=split)

            if max_stories:
                ds = ds.select(range(min(max_stories, len(ds))))

            print(f"Tokenizing {len(ds)} stories → {bin_file} ...")
            # Tokenize in chunks to keep peak RAM low
            tmp_file = bin_file.with_suffix('.tmp')
            total_tokens = 0
            with open(tmp_file, 'wb') as f:
                chunk_buf = []
                flush_every = 50_000  # stories
                for i, story in enumerate(ds):
                    tokens = tokenizer.encode(story[text_field])
                    chunk_buf.extend(tokens)
                    chunk_buf.append(tokenizer.eos_token_id)
                    if (i + 1) % flush_every == 0:
                        arr = np.array(chunk_buf, dtype=np.uint16)
                        arr.tofile(f)
                        total_tokens += len(chunk_buf)
                        chunk_buf = []
                # flush remainder
                if chunk_buf:
                    arr = np.array(chunk_buf, dtype=np.uint16)
                    arr.tofile(f)
                    total_tokens += len(chunk_buf)

            tmp_file.rename(bin_file)
            print(f"  Cached {total_tokens:,} tokens ({bin_file.stat().st_size / 1e6:.0f} MB)")
            self.tokens = np.memmap(bin_file, dtype=np.uint16, mode='r')

        self.n_sequences = (len(self.tokens) - 1) // seq_len
        print(f"  {len(self.tokens):,} tokens → {self.n_sequences:,} sequences of length {seq_len}")

    def __len__(self):
        return self.n_sequences

    def __getitem__(self, idx):
        start = idx * self.seq_len
        chunk = torch.from_numpy(
            self.tokens[start:start + self.seq_len + 1].astype(np.int64)
        )
        return chunk[:-1], chunk[1:]


# =============================================================================
# Learning rate schedule (cosine with warmup)
# =============================================================================

def get_lr(step: int, config: TrainConfig, total_steps: int) -> float:
    # Warmup
    if step < config.warmup_steps:
        return config.lr * step / config.warmup_steps
    # Cosine decay
    progress = (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps)
    return config.min_lr + 0.5 * (config.lr - config.min_lr) * (1.0 + __import__('math').cos(__import__('math').pi * progress))


# =============================================================================
# Training loop
# =============================================================================

def train(model, train_loader, val_loader, config: TrainConfig,
          exp_name: str, device: str):
    """Train a model and return metrics."""

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*60}")
    print(f"Training: {exp_name}")
    print(f"Parameters: {n_params:,} ({n_params/1e6:.1f}M)")
    print(f"Device: {device}")
    print(f"{'='*60}\n")

    # Optimizer
    # Separate weight decay for different param groups
    decay_params = [p for n, p in model.named_parameters()
                    if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters()
                      if p.requires_grad and p.dim() < 2]
    optim_groups = [
        {'params': decay_params, 'weight_decay': config.weight_decay},
        {'params': nodecay_params, 'weight_decay': 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=config.lr, betas=(0.9, 0.95))

    # AMP scaler (only for CUDA)
    use_amp = config.use_amp and device == 'cuda'
    scaler = GradScaler('cuda') if use_amp else None
    amp_dtype = torch.float16 if use_amp else torch.float32

    # Training state
    total_steps = len(train_loader) * config.epochs
    step = 0
    best_val_loss = float('inf')
    metrics = {
        'train_losses': [],
        'val_losses': [],
        'tokens_per_sec': [],
        'config': exp_name,
        'n_params': n_params,
    }

    # Checkpoint dir
    ckpt_dir = Path(config.output_dir) / exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    patience = 5          # number of evals without improvement
    patience_counter = 0
    min_delta = 1e-4      # minimum improvement to count as "better"
    for epoch in range(config.epochs):
        model.train()
        epoch_start = time.time()
        epoch_tokens = 0

        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)

            # LR schedule
            lr = get_lr(step, config, total_steps)
            for pg in optimizer.param_groups:
                pg['lr'] = lr

            # Forward
            if use_amp:
                with autocast('cuda', dtype=amp_dtype):
                    logits, loss = model(x, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits, loss = model(x, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)

            # Track tokens
            batch_tokens = x.numel()
            epoch_tokens += batch_tokens

            # Logging
            if step % config.log_interval == 0:
                elapsed = time.time() - epoch_start
                tok_per_sec = epoch_tokens / max(elapsed, 1e-6)
                metrics['train_losses'].append({
                    'step': step, 'loss': loss.item(), 'lr': lr
                })
                metrics['tokens_per_sec'].append(tok_per_sec)
                print(f"  step {step:>6d} | epoch {epoch} | "
                      f"loss {loss.item():.4f} | lr {lr:.2e} | "
                      f"{tok_per_sec:,.0f} tok/s")

            # Evaluation
            if step > 0 and step % config.eval_interval == 0:
                val_loss = evaluate(model, val_loader, device, use_amp,
                                    amp_dtype, max_batches=50)
                metrics['val_losses'].append({
                    'step': step, 'val_loss': val_loss
                })
                print(f"  >>> val_loss: {val_loss:.4f} "
                      f"{'(new best!)' if val_loss < best_val_loss else ''}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    torch.save({
                        'model': model.state_dict(),
                        'step': step,
                        'val_loss': val_loss,
                    }, ckpt_dir / 'best.pt')
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"  Early stopping at step {step} "
                              f"(no improvement for {patience} evals)")
                        break
                model.train()

            # Checkpoint (rolling: keep only max_checkpoints most recent)
            if step > 0 and step % config.save_interval == 0:
                torch.save({
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'step': step,
                    'config': config,
                }, ckpt_dir / f'ckpt_{step}.pt')
                # Remove old checkpoints beyond max_checkpoints
                ckpts = sorted(ckpt_dir.glob('ckpt_*.pt'),
                               key=lambda p: p.stat().st_mtime)
                for old in ckpts[:-config.max_checkpoints]:
                    old.unlink()
                    print(f"  Removed old checkpoint: {old.name}")

            step += 1

        # End of epoch eval
        val_loss = evaluate(model, val_loader, device, use_amp,
                            amp_dtype, max_batches=100)
        epoch_time = time.time() - epoch_start
        print(f"\n  Epoch {epoch} complete: {epoch_time:.0f}s | "
              f"val_loss: {val_loss:.4f}\n")
        if patience_counter >= patience:
            break

    # Final metrics
    metrics['best_val_loss'] = best_val_loss
    metrics['total_steps'] = step

    # Save metrics
    with open(ckpt_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    return metrics


@torch.no_grad()
def evaluate(model, val_loader, device, use_amp, amp_dtype, max_batches=50):
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0
    n_batches = 0

    for x, y in val_loader:
        if n_batches >= max_batches:
            break
        x, y = x.to(device), y.to(device)

        if use_amp:
            with autocast('cuda', dtype=amp_dtype):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


# =============================================================================
# Text generation (for qualitative evaluation)
# =============================================================================

@torch.no_grad()
def generate(model, tokenizer, prompt: str, max_tokens: int = 200,
             temperature: float = 0.8, top_k: int = 50,
             device: str = 'cpu') -> str:
    """Generate text from a prompt."""
    model.eval()
    tokens = tokenizer.encode(prompt)
    tokens = torch.tensor([tokens], dtype=torch.long, device=device)

    for _ in range(max_tokens):
        # Crop to max_seq_len if needed
        idx_cond = tokens if tokens.size(1) <= 512 else tokens[:, -512:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature

        # Top-k filtering
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('inf')

        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        tokens = torch.cat([tokens, next_token], dim=1)

        if next_token.item() == tokenizer.eos_token_id:
            break

    return tokenizer.decode(tokens[0].tolist())


# =============================================================================
# Architecture factory
# =============================================================================

def create_model(arch: str, vocab_size: int) -> nn.Module:
    """Create a model by architecture name."""

    if arch == 'multiscale':
        # V-cycle: Fine(4) → Coarse(3) → Fine(4), ~30M
        config = MultiscaleConfig(vocab_size=vocab_size)
        return MultiscaleTransformer(config)

    elif arch == 'multiscale_wcycle':
        # W-cycle variant: 2 V-cycles with fewer layers each
        config = MultiscaleConfig(
            vocab_size=vocab_size,
            n_fine_layers_pre=3,
            n_fine_layers_post=3,
            n_coarse_layers=2,
            n_vcycles=2,
        )
        return MultiscaleTransformer(config)

    elif arch == 'multiscale_deep_coarse':
        # More coarse layers, fewer fine layers
        config = MultiscaleConfig(
            vocab_size=vocab_size,
            n_fine_layers_pre=3,
            n_fine_layers_post=3,
            n_coarse_layers=5,
        )
        return MultiscaleTransformer(config)

    elif arch == 'baseline_full_attn':
        # Standard GPT-2 style, full attention, ~30M
        config = BaselineConfig(vocab_size=vocab_size, n_layers=12)
        return BaselineTransformer(config)

    elif arch == 'baseline_local_only':
        # Local attention only (ablation: is coarse scale helpful?)
        config = BaselineConfig(vocab_size=vocab_size, n_layers=12)
        return LocalOnlyTransformer(config, window_size=64)

    else:
        raise ValueError(f"Unknown architecture: {arch}")


ALL_ARCHITECTURES = [
    'multiscale',
    'multiscale_wcycle',
    'multiscale_deep_coarse',
    'baseline_full_attn',
    'baseline_local_only',
]


# =============================================================================
# Main experiment runner
# =============================================================================

def run_experiment(arch: str, seed: int, train_config: TrainConfig):
    """Run a single experiment (one architecture, one seed)."""

    # Set seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = train_config.resolve_device()

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(train_config.tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    vocab_size = tokenizer.vocab_size

    # Dataset
    train_dataset = TinyStoriesDataset(
        'train', tokenizer, train_config.seq_len)
    val_dataset = TinyStoriesDataset(
        'validation', tokenizer, train_config.seq_len)

    train_loader = DataLoader(
        train_dataset, batch_size=train_config.batch_size,
        shuffle=True, num_workers=2, pin_memory=True,
        drop_last=True)
    val_loader = DataLoader(
        val_dataset, batch_size=train_config.batch_size,
        shuffle=False, num_workers=2, pin_memory=True)

    # Model
    model = create_model(arch, vocab_size)

    # Train
    exp_name = f"{arch}_seed{seed}_{datetime.now():%Y%m%d_%H%M}"
    metrics = train(model, train_loader, val_loader,
                    train_config, exp_name, device)

    # Generate samples
    prompts = [
        "Once upon a time, there was a",
        "The little girl went to the",
        "One day, the boy found a",
    ]
    samples = []
    for p in prompts:
        text = generate(model, tokenizer, p, device=device)
        samples.append(text)
        print(f"\n  Prompt: {p}")
        print(f"  Generated: {text[:200]}")

    metrics['samples'] = samples
    return metrics


def run_full_experiment(train_config: TrainConfig):
    """Run the complete experiment grid."""
    seeds = [42, 123, 456]
    results = {}

    for arch in ALL_ARCHITECTURES:
        results[arch] = {}
        for seed in seeds:
            print(f"\n{'#'*60}")
            print(f"# Architecture: {arch} | Seed: {seed}")
            print(f"{'#'*60}")

            metrics = run_experiment(arch, seed, train_config)
            results[arch][seed] = metrics

    # Save combined results
    out_path = Path(train_config.output_dir) / 'full_results.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    # Print summary
    print(f"\n{'='*70}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*70}")
    for arch in ALL_ARCHITECTURES:
        val_losses = [results[arch][s]['best_val_loss'] for s in seeds]
        mean_loss = sum(val_losses) / len(val_losses)
        std_loss = (sum((l - mean_loss)**2 for l in val_losses) / len(val_losses)) ** 0.5
        n_params = results[arch][seeds[0]]['n_params']
        print(f"  {arch:30s} | {n_params/1e6:5.1f}M | "
              f"val_loss: {mean_loss:.4f} ± {std_loss:.4f}")


def run_screening(train_config: TrainConfig):
    """Quick screen: 1 epoch, 1 seed per architecture."""
    train_config.epochs = 1
    seed = 42

    results = {}
    for arch in ALL_ARCHITECTURES:
        print(f"\n{'#'*60}")
        print(f"# SCREENING: {arch}")
        print(f"{'#'*60}")

        metrics = run_experiment(arch, seed, train_config)
        results[arch] = metrics

    print(f"\n{'='*70}")
    print("SCREENING RESULTS (1 epoch, seed=42)")
    print(f"{'='*70}")
    for arch in ALL_ARCHITECTURES:
        n_params = results[arch]['n_params']
        val_loss = results[arch]['best_val_loss']
        print(f"  {arch:30s} | {n_params/1e6:5.1f}M | val_loss: {val_loss:.4f}")


# =============================================================================
# CLI
# =============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Multiscale Transformer Experiments')

    parser.add_argument('--mode', type=str, default='single',
                        choices=['single', 'screen', 'full'],
                        help='Experiment mode')
    parser.add_argument('--arch', type=str, default='multiscale',
                        choices=ALL_ARCHITECTURES,
                        help='Architecture (for single mode)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--seq_len', type=int, default=512)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--output_dir', type=str, default='experiments')
    parser.add_argument('--generate', action='store_true',
                        help='Generate samples from a trained model')

    args = parser.parse_args()

    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        device=args.device,
        output_dir=args.output_dir,
        seed=args.seed,
    )

    if args.mode == 'full':
        run_full_experiment(config)
    elif args.mode == 'screen':
        run_screening(config)
    else:
        run_experiment(args.arch, args.seed, config)
