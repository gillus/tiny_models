"""
Generate text samples from a trained checkpoint.

Usage:
    # Basic usage
    python sample.py --checkpoint experiments/multiscale_seed42_xxx/best.pt

    # Custom prompts
    python sample.py --checkpoint best.pt --prompt "The little dog"

    # Multiple samples with different temperatures
    python sample.py --checkpoint best.pt --n_samples 10 --temperature 0.8

    # Interactive mode
    python sample.py --checkpoint best.pt --interactive

    # Batch prompts from file (one per line)
    python sample.py --checkpoint best.pt --prompts_file prompts.txt

    # Compare two checkpoints side by side
    python sample.py --checkpoint best.pt --checkpoint2 baseline_best.pt --prompt "Once upon a time"
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from model import (
    MultiscaleTransformer, MultiscaleConfig,
    BaselineTransformer, BaselineConfig,
    LocalOnlyTransformer,
)


DEFAULT_PROMPTS = [
    "Once upon a time, there was a",
    "The little girl went to the",
    "One day, the boy found a",
    "There was a big, friendly",
    "The cat and the dog were",
    "Mom said to the little boy",
    "The princess lived in a",
    "It was a sunny day and",
]


def detect_architecture(checkpoint_path: str, vocab_size: int):
    """
    Detect which architecture a checkpoint belongs to based on its keys.
    Returns an instantiated model with the right architecture.
    """
    state_dict = torch.load(checkpoint_path, map_location='cpu')

    # Handle both full checkpoints and model-only checkpoints
    if 'model' in state_dict:
        keys = set(state_dict['model'].keys())
        model_state = state_dict['model']
        meta = {k: v for k, v in state_dict.items() if k != 'model'}
    else:
        keys = set(state_dict.keys())
        model_state = state_dict
        meta = {}

    # Detect by unique keys
    has_pool = any('pool' in k for k in keys)
    has_fine_pre = any('fine_pre' in k for k in keys)
    has_coarse = any('coarse' in k for k in keys)
    has_layers = any(k.startswith('layers.') for k in keys)

    if has_pool and has_fine_pre and has_coarse:
        # Count layers to distinguish variants
        n_fine_pre = max(
            int(k.split('.')[1]) for k in keys
            if k.startswith('fine_pre.')
        ) + 1
        n_fine_post = max(
            int(k.split('.')[1]) for k in keys
            if k.startswith('fine_post.')
        ) + 1
        n_coarse = max(
            int(k.split('.')[1]) for k in keys
            if k.startswith('coarse_layers.')
        ) + 1

        print(f"Detected: MultiscaleTransformer "
              f"(fine_pre={n_fine_pre}, coarse={n_coarse}, "
              f"fine_post={n_fine_post})")

        config = MultiscaleConfig(
            vocab_size=vocab_size,
            n_fine_layers_pre=n_fine_pre,
            n_fine_layers_post=n_fine_post,
            n_coarse_layers=n_coarse,
        )
        model = MultiscaleTransformer(config)

    elif has_layers:
        n_layers = max(
            int(k.split('.')[1]) for k in keys
            if k.startswith('layers.')
        ) + 1

        # Check if it uses local attention
        # LocalCausalAttention has a 'window_size' attribute
        sample_key = [k for k in keys if 'attn.qkv' in k][0]
        is_local = any('attn.rope' in k and 'layers.0' in k for k in keys)

        # Heuristic: check attention weight shapes to distinguish
        # local vs full (they have the same keys, so check layer count)
        config = BaselineConfig(vocab_size=vocab_size, n_layers=n_layers)

        # Try loading as baseline first, fall back to local
        print(f"Detected: Transformer with {n_layers} layers")
        print(f"  (Cannot distinguish full vs local attention from keys alone)")
        print(f"  Trying BaselineTransformer...")

        model = BaselineTransformer(config)

    else:
        raise ValueError(f"Cannot detect architecture from checkpoint keys")

    # Load weights
    model.load_state_dict(model_state, strict=True)
    return model, meta


@torch.no_grad()
def generate(model, tokenizer, prompt: str, max_tokens: int = 200,
             temperature: float = 0.8, top_k: int = 50, top_p: float = 0.9,
             device: str = 'cpu', repetition_penalty: float = 1.1) -> str:
    """Generate text with top-k, top-p, temperature, and repetition penalty."""
    model.eval()
    tokens = tokenizer.encode(prompt)
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    generated_tokens = []

    for _ in range(max_tokens):
        # Crop to max context
        idx = input_ids if input_ids.size(1) <= 512 else input_ids[:, -512:]
        logits, _ = model(idx)
        logits = logits[:, -1, :]  # last token logits

        # Repetition penalty
        if repetition_penalty != 1.0 and len(generated_tokens) > 0:
            for token_id in set(generated_tokens[-50:]):
                logits[0, token_id] /= repetition_penalty

        # Temperature
        logits = logits / temperature

        # Top-k filtering
        if top_k > 0:
            top_k_val = min(top_k, logits.size(-1))
            kth_val, _ = torch.topk(logits, top_k_val)
            logits[logits < kth_val[:, [-1]]] = -float('inf')

        # Top-p (nucleus) filtering
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(
                F.softmax(sorted_logits, dim=-1), dim=-1)
            # Remove tokens with cumulative prob above threshold
            sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
            sorted_logits[sorted_mask] = -float('inf')
            # Scatter back
            logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

        # Sample
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_ids = torch.cat([input_ids, next_token], dim=1)
        generated_tokens.append(next_token.item())

        # Stop on EOS
        if next_token.item() == tokenizer.eos_token_id:
            break

    return tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=True)


def sample_from_checkpoint(checkpoint_path: str, prompts: list,
                           n_samples: int = 1, temperature: float = 0.8,
                           top_k: int = 50, top_p: float = 0.9,
                           max_tokens: int = 200, device: str = 'auto',
                           tokenizer_name: str = 'EleutherAI/gpt-neo-125M',
                           repetition_penalty: float = 1.1):
    """Generate samples from a checkpoint."""

    # Resolve device
    if device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Load model
    print(f"Loading checkpoint: {checkpoint_path}")
    model, meta = detect_architecture(checkpoint_path, tokenizer.vocab_size)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,} ({n_params/1e6:.1f}M)")
    if meta:
        print(f"Checkpoint info: {json.dumps({k:v for k,v in meta.items() if k != 'optimizer'}, indent=2, default=str)}")
    print(f"Device: {device}")
    print()

    # Generate
    all_samples = []
    for prompt in prompts:
        print(f"{'─'*60}")
        print(f"Prompt: {prompt}")
        print(f"{'─'*60}")
        for i in range(n_samples):
            text = generate(
                model, tokenizer, prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                device=device,
                repetition_penalty=repetition_penalty,
            )
            if n_samples > 1:
                print(f"\n  [{i+1}] {text}")
            else:
                print(f"\n  {text}")
            all_samples.append({'prompt': prompt, 'sample': i, 'text': text})
        print()

    return all_samples


def interactive_mode(checkpoint_path: str, device: str = 'auto',
                     tokenizer_name: str = 'EleutherAI/gpt-neo-125M',
                     **kwargs):
    """Interactive prompt-response loop."""

    if device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    print(f"Loading checkpoint: {checkpoint_path}")
    model, meta = detect_architecture(checkpoint_path, tokenizer.vocab_size)
    model = model.to(device)
    print(f"Model loaded. Type a prompt and press Enter. Type 'quit' to exit.\n")

    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if prompt.lower() in ('quit', 'exit', 'q'):
            break
        if not prompt:
            continue

        text = generate(model, tokenizer, prompt, device=device, **kwargs)
        print(f"\n{text}\n")


def compare_checkpoints(ckpt1: str, ckpt2: str, prompts: list,
                        device: str = 'auto',
                        tokenizer_name: str = 'EleutherAI/gpt-neo-125M',
                        **kwargs):
    """Generate from two checkpoints side by side."""

    if device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    print(f"Loading model A: {ckpt1}")
    model_a, meta_a = detect_architecture(ckpt1, tokenizer.vocab_size)
    model_a = model_a.to(device)

    print(f"Loading model B: {ckpt2}")
    model_b, meta_b = detect_architecture(ckpt2, tokenizer.vocab_size)
    model_b = model_b.to(device)

    for prompt in prompts:
        print(f"\n{'═'*60}")
        print(f"Prompt: {prompt}")
        print(f"{'═'*60}")

        # Use same seed for fair comparison
        torch.manual_seed(42)
        text_a = generate(model_a, tokenizer, prompt, device=device, **kwargs)
        torch.manual_seed(42)
        text_b = generate(model_b, tokenizer, prompt, device=device, **kwargs)

        name_a = Path(ckpt1).parent.name
        name_b = Path(ckpt2).parent.name
        print(f"\n  [{name_a}]:")
        print(f"  {text_a}")
        print(f"\n  [{name_b}]:")
        print(f"  {text_b}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate text from checkpoint')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to .pt checkpoint')
    parser.add_argument('--checkpoint2', type=str, default=None,
                        help='Second checkpoint for comparison mode')

    # Prompts
    parser.add_argument('--prompt', type=str, default=None,
                        help='Single prompt to generate from')
    parser.add_argument('--prompts_file', type=str, default=None,
                        help='File with one prompt per line')
    parser.add_argument('--interactive', action='store_true',
                        help='Interactive mode')

    # Generation params
    parser.add_argument('--n_samples', type=int, default=1,
                        help='Number of samples per prompt')
    parser.add_argument('--max_tokens', type=int, default=200,
                        help='Max tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--top_k', type=int, default=50)
    parser.add_argument('--top_p', type=float, default=0.9)
    parser.add_argument('--repetition_penalty', type=float, default=1.1)

    # Device & tokenizer
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--tokenizer', type=str,
                        default='EleutherAI/gpt-neo-125M')

    # Output
    parser.add_argument('--output', type=str, default=None,
                        help='Save samples to JSON file')

    args = parser.parse_args()

    gen_kwargs = dict(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    )

    if args.interactive:
        interactive_mode(args.checkpoint, args.device, args.tokenizer,
                         **gen_kwargs)
    elif args.checkpoint2:
        # Comparison mode
        if args.prompt:
            prompts = [args.prompt]
        elif args.prompts_file:
            prompts = Path(args.prompts_file).read_text().strip().split('\n')
        else:
            prompts = DEFAULT_PROMPTS

        compare_checkpoints(args.checkpoint, args.checkpoint2, prompts,
                            args.device, args.tokenizer, **gen_kwargs)
    else:
        # Standard generation
        if args.prompt:
            prompts = [args.prompt]
        elif args.prompts_file:
            prompts = Path(args.prompts_file).read_text().strip().split('\n')
        else:
            prompts = DEFAULT_PROMPTS

        samples = sample_from_checkpoint(
            args.checkpoint, prompts,
            n_samples=args.n_samples,
            device=args.device,
            tokenizer_name=args.tokenizer,
            **gen_kwargs,
        )

        if args.output:
            with open(args.output, 'w') as f:
                json.dump(samples, f, indent=2)
            print(f"\nSaved {len(samples)} samples to {args.output}")
