"""Flexible experiment framework for testing model, data, and tokenizer choices.

Decouples the axes of variation (tokenizer, dataset, architecture, hyperparams)
so each can be changed independently.  Experiments are defined as YAML/JSON
configs or constructed programmatically.

Usage:
    # Run a single experiment from config
    python experiment.py run experiments/configs/my_experiment.yaml

    # Run a multi-variant comparison
    python experiment.py run experiments/configs/tokenizer_study.yaml

    # Compare past results
    python experiment.py compare experiments/run_A experiments/run_B

    # List completed experiments
    python experiment.py list
"""

import argparse
import json
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from model import (
    MultiscaleTransformer, MultiscaleConfig,
    BaselineTransformer, BaselineConfig,
    LocalOnlyTransformer,
)
from train import TinyStoriesDataset, train as train_loop, generate, TrainConfig

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


# =============================================================================
# Experiment configuration
# =============================================================================

@dataclass
class ExperimentConfig:
    """All knobs for a single experiment run.

    Axes of variation:
        tokenizer       - Any HuggingFace tokenizer (BPE, char-level, unigram, …)
        dataset          - Any HuggingFace text dataset
        arch             - Model architecture name
        model_overrides  - Override any model config field (d_model, n_layers, …)
        Training hyperparams (lr, batch_size, seq_len, epochs, …)
    """
    name: str = "default"
    description: str = ""

    # --- Tokenizer ---
    tokenizer: str = "roneneldan/TinyStories-33M"

    # --- Dataset ---
    dataset: str = "roneneldan/TinyStories"
    dataset_text_field: str = "text"
    max_train_stories: Optional[int] = None
    max_val_stories: Optional[int] = None

    # --- Model ---
    arch: str = "baseline_full_attn"
    model_overrides: Dict[str, Any] = field(default_factory=dict)

    # --- Training ---
    seq_len: int = 512
    batch_size: int = 64
    epochs: int = 2
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    use_amp: bool = True

    # --- Eval & logging ---
    log_interval: int = 100
    eval_interval: int = 500
    save_interval: int = 1000
    max_checkpoints: int = 3

    # --- Control ---
    seed: int = 42
    device: str = "auto"
    output_dir: str = "experiments"


# =============================================================================
# Model factory (with overrides)
# =============================================================================

def build_model(arch: str, vocab_size: int,
                overrides: Dict[str, Any] = None) -> nn.Module:
    """Create a model, applying optional config overrides.

    Same architectures as train.py's create_model, but any model config
    field can be overridden via the ``overrides`` dict.
    """
    overrides = dict(overrides or {})

    def _pick(config_cls, defaults=None):
        kwargs = dict(defaults or {})
        for k, v in list(overrides.items()):
            if hasattr(config_cls, k) and k != 'vocab_size':
                kwargs[k] = v
        return kwargs

    if arch == 'multiscale':
        cfg = MultiscaleConfig(vocab_size=vocab_size,
                               **_pick(MultiscaleConfig))
        return MultiscaleTransformer(cfg)

    elif arch == 'multiscale_wcycle':
        defaults = dict(n_fine_layers_pre=3, n_fine_layers_post=3,
                        n_coarse_layers=2, n_vcycles=2)
        cfg = MultiscaleConfig(vocab_size=vocab_size,
                               **_pick(MultiscaleConfig, defaults))
        return MultiscaleTransformer(cfg)

    elif arch == 'multiscale_deep_coarse':
        defaults = dict(n_fine_layers_pre=3, n_fine_layers_post=3,
                        n_coarse_layers=5)
        cfg = MultiscaleConfig(vocab_size=vocab_size,
                               **_pick(MultiscaleConfig, defaults))
        return MultiscaleTransformer(cfg)

    elif arch == 'baseline_full_attn':
        defaults = dict(n_layers=12)
        cfg = BaselineConfig(vocab_size=vocab_size,
                             **_pick(BaselineConfig, defaults))
        return BaselineTransformer(cfg)

    elif arch == 'baseline_local_only':
        window_size = overrides.pop('window_size', 64)
        defaults = dict(n_layers=12)
        cfg = BaselineConfig(vocab_size=vocab_size,
                             **_pick(BaselineConfig, defaults))
        return LocalOnlyTransformer(cfg, window_size=window_size)

    else:
        raise ValueError(f"Unknown architecture: {arch}")


# =============================================================================
# Run a single experiment
# =============================================================================

def run(config: ExperimentConfig) -> dict:
    """Run a single experiment and return metrics."""

    # Seed
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    device = _resolve_device(config.device)

    # Tokenizer
    print(f"Loading tokenizer: {config.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    vocab_size = tokenizer.vocab_size
    print(f"  Vocab size: {vocab_size:,}")

    # Dataset
    train_dataset = TinyStoriesDataset(
        'train', tokenizer, config.seq_len,
        max_stories=config.max_train_stories,
        dataset_name=config.dataset,
        text_field=config.dataset_text_field,
    )
    val_dataset = TinyStoriesDataset(
        'validation', tokenizer, config.seq_len,
        max_stories=config.max_val_stories,
        dataset_name=config.dataset,
        text_field=config.dataset_text_field,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size,
        shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size,
        shuffle=False, num_workers=2, pin_memory=True)

    # Model
    model = build_model(config.arch, vocab_size, config.model_overrides)

    # Map to TrainConfig for the training loop
    train_config = TrainConfig(
        dataset=config.dataset,
        seq_len=config.seq_len,
        tokenizer_name=config.tokenizer,
        batch_size=config.batch_size,
        epochs=config.epochs,
        lr=config.lr,
        min_lr=config.min_lr,
        warmup_steps=config.warmup_steps,
        weight_decay=config.weight_decay,
        grad_clip=config.grad_clip,
        use_amp=config.use_amp,
        log_interval=config.log_interval,
        eval_interval=config.eval_interval,
        save_interval=config.save_interval,
        max_checkpoints=config.max_checkpoints,
        seed=config.seed,
        output_dir=config.output_dir,
        device=config.device,
    )

    # Experiment name & directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{config.name}_seed{config.seed}_{timestamp}"
    exp_dir = Path(config.output_dir) / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Save full experiment config
    _save_config(config, exp_dir)

    # Train
    metrics = train_loop(model, train_loader, val_loader,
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
        samples.append({'prompt': p, 'generated': text})
        print(f"\n  Prompt: {p}")
        print(f"  Generated: {text[:200]}")

    metrics['samples'] = samples
    metrics['experiment_config'] = asdict(config)

    # Save enriched metrics (overwrites the one from train_loop)
    with open(exp_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"\nResults saved to {exp_dir}")
    return metrics


# =============================================================================
# Run multiple variants & compare
# =============================================================================

def run_comparison(configs: List[ExperimentConfig]) -> dict:
    """Run multiple experiment variants and produce a comparison."""
    results = {}
    for config in configs:
        print(f"\n{'#' * 60}")
        print(f"# {config.name}: {config.description}")
        print(f"{'#' * 60}")
        metrics = run(config)
        results[config.name] = metrics

    print_comparison(results)

    # Save combined results
    base_dir = Path(configs[0].output_dir)
    comparison_dir = base_dir / f"comparison_{datetime.now():%Y%m%d_%H%M%S}"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    with open(comparison_dir / 'comparison.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nComparison saved to {comparison_dir}")
    return results


# =============================================================================
# Results: compare, list
# =============================================================================

def print_comparison(results: dict):
    """Print a comparison table."""
    print(f"\n{'=' * 80}")
    print("EXPERIMENT COMPARISON")
    print(f"{'=' * 80}")
    header = f"{'Name':<35s} | {'Params':>8s} | {'Val Loss':>9s} | {'Steps':>6s}"
    print(header)
    print('-' * len(header))
    for name, m in results.items():
        n_params = m.get('n_params', 0)
        val_loss = m.get('best_val_loss', float('inf'))
        steps = m.get('total_steps', 0)
        print(f"{name:<35s} | {n_params/1e6:>7.1f}M | {val_loss:>9.4f} | {steps:>6d}")


def compare(*experiment_dirs: str) -> dict:
    """Load and compare results from completed experiment directories."""
    results = {}
    for d in experiment_dirs:
        p = Path(d)
        metrics_file = p / 'metrics.json'
        if not metrics_file.exists():
            print(f"Warning: {metrics_file} not found, skipping")
            continue
        with open(metrics_file) as f:
            metrics = json.load(f)

        # Use experiment name from saved config if available
        name = p.name
        for cfg_name in ('experiment_config.yaml', 'experiment_config.json'):
            cfg_file = p / cfg_name
            if cfg_file.exists():
                loader = (yaml.safe_load if cfg_name.endswith('.yaml') and HAS_YAML
                          else json.load)
                with open(cfg_file) as f:
                    exp_cfg = loader(f)
                name = exp_cfg.get('name', name)
                break
        results[name] = metrics

    if results:
        print_comparison(results)
    return results


def list_experiments(output_dir: str = "experiments"):
    """List all completed experiments with their results."""
    exp_path = Path(output_dir)
    if not exp_path.exists():
        print("No experiments directory found.")
        return

    rows = []
    for d in sorted(exp_path.iterdir()):
        if d.is_dir() and (d / 'metrics.json').exists():
            with open(d / 'metrics.json') as f:
                m = json.load(f)
            rows.append((d.name, m))

    if not rows:
        print("No completed experiments found.")
        return

    print(f"\n{'=' * 80}")
    print("COMPLETED EXPERIMENTS")
    print(f"{'=' * 80}")
    for name, m in rows:
        n_params = m.get('n_params', 0)
        val_loss = m.get('best_val_loss', '?')
        vl = f"{val_loss:.4f}" if isinstance(val_loss, float) else str(val_loss)
        print(f"  {name:<55s} | {n_params/1e6:>5.1f}M | val_loss: {vl}")


# =============================================================================
# Config loading (YAML / JSON)
# =============================================================================

def configs_from_file(path: str) -> List[ExperimentConfig]:
    """Load experiment config(s) from a YAML or JSON file.

    Supports two formats:
      1. Single experiment — flat dict of config fields.
      2. Multi-variant — shared fields + ``variants`` list.

    Example (YAML)::

        name: tokenizer_study
        dataset: roneneldan/TinyStories
        epochs: 1
        variants:
          - name: bpe_small
            tokenizer: roneneldan/TinyStories-33M
          - name: gpt2_tok
            tokenizer: gpt2
    """
    p = Path(path)
    if p.suffix in ('.yaml', '.yml'):
        if not HAS_YAML:
            raise ImportError("pyyaml is required for YAML configs: pip install pyyaml")
        with open(p) as f:
            raw = yaml.safe_load(f)
    else:
        with open(p) as f:
            raw = json.load(f)

    if 'variants' in raw:
        shared = {k: v for k, v in raw.items() if k != 'variants'}
        return [_dict_to_config({**shared, **v}) for v in raw['variants']]
    return [_dict_to_config(raw)]


def _dict_to_config(d: dict) -> ExperimentConfig:
    """Convert a flat dict to ExperimentConfig.

    Keys that don't match a known field are routed into ``model_overrides``.
    """
    known = {f.name for f in ExperimentConfig.__dataclass_fields__.values()}
    kwargs = {}
    extra = {}
    for k, v in d.items():
        if k in known:
            kwargs[k] = v
        else:
            extra[k] = v

    if extra:
        overrides = kwargs.get('model_overrides', {})
        overrides.update(extra)
        kwargs['model_overrides'] = overrides

    return ExperimentConfig(**kwargs)


# =============================================================================
# Helpers
# =============================================================================

def _resolve_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


def _save_config(config: ExperimentConfig, exp_dir: Path):
    """Save experiment config as JSON (always) and YAML (if available)."""
    d = asdict(config)
    with open(exp_dir / 'experiment_config.json', 'w') as f:
        json.dump(d, f, indent=2, default=str)
    if HAS_YAML:
        with open(exp_dir / 'experiment_config.yaml', 'w') as f:
            yaml.dump(d, f, default_flow_style=False, sort_keys=False)


# =============================================================================
# CLI
# =============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Experiment framework for model/data/tokenizer comparisons')
    sub = parser.add_subparsers(dest='command')

    # run
    run_p = sub.add_parser('run', help='Run experiment(s) from a config file')
    run_p.add_argument('config', help='Path to YAML/JSON config file')
    run_p.add_argument('--device', default=None, help='Override device')
    run_p.add_argument('--epochs', type=int, default=None)
    run_p.add_argument('--batch_size', type=int, default=None)

    # compare
    cmp_p = sub.add_parser('compare', help='Compare results from experiment dirs')
    cmp_p.add_argument('dirs', nargs='+', help='Experiment result directories')

    # list
    ls_p = sub.add_parser('list', help='List completed experiments')
    ls_p.add_argument('--output_dir', default='experiments')

    args = parser.parse_args()

    if args.command == 'run':
        configs = configs_from_file(args.config)
        for c in configs:
            if args.device:
                c.device = args.device
            if args.epochs is not None:
                c.epochs = args.epochs
            if args.batch_size is not None:
                c.batch_size = args.batch_size

        if len(configs) == 1:
            run(configs[0])
        else:
            run_comparison(configs)

    elif args.command == 'compare':
        compare(*args.dirs)

    elif args.command == 'list':
        list_experiments(args.output_dir)

    else:
        parser.print_help()
