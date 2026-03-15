# Multiscale Transformer for Language Modeling

## The Intuition: Multigrid Methods Meet Language

In computational fluid dynamics (CFD), multigrid methods solve differential equations 
by operating on multiple grid resolutions simultaneously:

- **Fine grid** → resolves high-frequency local patterns (turbulence, boundary layers)
- **Coarse grid** → resolves low-frequency global patterns (large-scale flow structures)
- **V-cycle** → information flows fine→coarse→fine, iteratively refining both scales

Natural language has a strikingly similar hierarchical structure:

- **Token level** → syntax, local word patterns, grammar ("the cat sat on the")
- **Sentence level** → narrative structure, character tracking, topic flow
- **Paragraph level** → story arc, argument structure

Standard transformers force a single flat attention mechanism to learn ALL of these 
patterns at once. This is like solving Navier-Stokes with a single uniform grid — 
it works, but it's inefficient. The fine grid wastes compute on global patterns, 
and the coarse grid wastes compute on local patterns.

**Hypothesis:** A multiscale architecture that explicitly separates local (token) 
and global (sentence) processing, with bidirectional information flow between scales, 
will be more parameter-efficient than a flat transformer at the same scale.


## Architecture

### V-Cycle (Single Pass)

```
Input tokens (B, T, d_model)
     │
     ▼
┌──────────────────────────────────────┐
│       Fine Layers (pre-coarse)       │   4 layers, local windowed attention
│       window_size = 64 tokens        │   Learns: syntax, local coherence
│       d_model = 384, 6 heads         │   Cost: O(T × W) per layer
└──────────────────┬───────────────────┘
                   │
                   ▼ ─── RESTRICTION ───
                   │    Pool every 16 tokens → 1 sentence token
                   │    Learned attention-weighted pooling
                   │    (T=512 → 32 sentence tokens)
                   │
┌──────────────────┴───────────────────┐
│        Coarse Layers                 │   3 layers, FULL causal attention
│        Full attention on 32 tokens   │   Learns: narrative, characters
│        d_model = 384, 6 heads        │   Cost: O(32²) = cheap!
└──────────────────┬───────────────────┘
                   │
                   ▼ ─── PROLONGATION ──
                   │    Broadcast sentence repr → token positions
                   │    Gated fusion: token_repr + α × sentence_repr
                   │
┌──────────────────┴───────────────────┐
│       Fine Layers (post-coarse)      │   4 layers, local windowed attention
│       window_size = 64 tokens        │   Refines: local output enriched
│       d_model = 384, 6 heads         │   with global context
└──────────────────┬───────────────────┘
                   │
                   ▼
              LM head → logits (B, T, vocab)
```

### W-Cycle (Double Pass)

Same structure but the V-cycle repeats twice. In multigrid terms, this is a 
W-cycle — it allows deeper refinement at the cost of ~2× compute:

```
Fine → Coarse → Fine → Coarse → Fine
```


## Key Design Decisions

### Why Learned Pooling (not just mean)?

Mean pooling treats all tokens in a chunk equally. But in language, some tokens 
carry much more sentence-level information than others (verbs, nouns vs articles). 
The learned pooling uses an attention query that learns which tokens to weight 
more heavily when creating the sentence representation.

### Why Gated Fusion (not just addition)?

When broadcasting coarse information back to token level, not every token 
benefits equally from global context. The gate learns when to incorporate 
sentence-level information (e.g., pronouns need coreference info from the 
sentence level) and when to ignore it (e.g., common function words).

### Why RoPE at Both Scales?

Position information at the coarse scale represents *sentence position* in the 
document, not token position. Using RoPE at both levels gives each scale 
appropriate positional awareness.

### Why Not Just More Layers?

The compute savings are real. At seq_len=512 with window_size=64:

| Component              | Attention cost (relative) |
|------------------------|---------------------------|
| Fine layers (8 total)  | 8 × 512 × 64 = 262,144   |
| Coarse layers (3)      | 3 × 32 × 32 = 3,072      |
| **Multiscale total**   | **265,216**               |
| Baseline (12 layers)   | 12 × 512 × 512 = 3,145,728 |
| **Speedup**            | **~12×** in attention ops |

The FFN costs are similar between architectures, but attention is where the 
savings compound at longer sequences.


## Experiment Design

### Architectures (5 variants, ~30M each)

| Name                    | Description                                        | Hypothesis                                             |
|-------------------------|----------------------------------------------------|--------------------------------------------------------|
| `multiscale`            | V-cycle: Fine(4)→Coarse(3)→Fine(4)                | Better parameter efficiency via scale separation       |
| `multiscale_wcycle`     | W-cycle: 2 V-cycles with fewer layers each         | Iterative refinement helps                             |
| `multiscale_deep_coarse`| More coarse layers (5), fewer fine (3+3)           | Global structure is the bottleneck for stories         |
| `baseline_full_attn`    | Standard GPT-2, 12 layers, full attention          | Control: flat architecture                             |
| `baseline_local_only`   | 12 layers, all local window attention              | Ablation: is the coarse scale actually needed?         |

### Training Protocol

- **Dataset:** TinyStories (~500M tokens)
- **Context length:** 512 tokens
- **Epochs:** 2 (screening: 1)
- **Seeds:** 3 per architecture (42, 123, 456)
- **Optimizer:** AdamW, cosine LR schedule with warmup
- **Mixed precision:** FP16 on CUDA

### Evaluation Metrics

1. **Validation loss** (primary) — lower = better language modeling
2. **Token throughput** (tok/sec) — measures computational efficiency
3. **Qualitative generation** — grammar, coherence, narrative quality
4. **Loss curve convergence speed** — how fast does each arch learn?

### What to Look For

The multiscale model should show:
- Similar or better val_loss than baseline at same parameter count
- Faster convergence (better loss at step 1000 vs step 5000)
- Better narrative coherence in generated stories (characters maintained, plot consistency)
- Faster wall-clock time per step (due to local attention)

The baseline should show:
- More fluid local text (it sees full context at every layer)
- Potentially higher final quality if 512 tokens is short enough that O(T²) isn't painful

The local-only model should show:
- Fast wall-clock time
- Poor narrative coherence (can't see beyond window_size=64)
- This validates that the coarse scale is doing useful work


## Quick Start

```bash
# Install dependencies
pip install torch datasets transformers

# Check parameter counts
python model.py

# Quick screening (1 epoch, ~4-5 hrs on RTX 2070)
python train.py --mode screen --device cuda

# Full experiment (2 epochs × 3 seeds × 5 archs, ~4-5 days on RTX 2070)
python train.py --mode full --device cuda

# Single model with custom settings
python train.py --arch multiscale --seed 42 --epochs 2 --batch_size 64

# On Apple Silicon
python train.py --arch multiscale --device mps --batch_size 32
```


## Extensions & Future Work

### Immediate (testable at 30M)

- **Asymmetric dimensions:** Use d_model=256 at fine scale, d_model=512 at coarse 
  (more capacity where global reasoning happens, less where it's just syntax)
- **Adaptive pooling stride:** Instead of fixed 16-token chunks, learn where to 
  place sentence boundaries (like SpaceByte/BLT)
- **Cross-attention fusion:** Instead of broadcast+gate, use cross-attention where 
  token queries attend to sentence keys/values

### Multigrid-Inspired (novel contributions)

- **Multiple V-cycles with shared weights:** Like real multigrid, iterate the 
  V-cycle with the *same* layers, letting representations refine over cycles
- **Full Multigrid (FMG):** Start at coarsest scale, solve, prolong, then V-cycle. 
  In language: first generate a sentence-level "plan", then refine to tokens
- **3-level hierarchy:** Token → Sentence → Paragraph, with nested V-cycles
- **Residual correction:** Coarse scale predicts a *correction* to the fine scale, 
  not a full representation (closer to actual multigrid math)

### Scaling (if promising at 30M)

- Test at 100M, 300M, 1B to see if advantages hold or vanish
- Test on longer sequences (2048, 4096) where the O(T×W) advantage grows
- Test on non-story data (code, Wikipedia) where hierarchy is different


## File Structure

```
multiscale_transformer/
├── model.py          # Architecture: MultiscaleTransformer, baselines, building blocks
├── train.py          # Training loop, experiment runner, generation
└── README.md         # This file
```


## References

- **Multigrid methods:** Briggs, Henson & McCormick, "A Multigrid Tutorial" (2000)
- **TinyStories:** Eldan & Li, "TinyStories: How Small Can Language Models Be and 
  Still Speak Coherent English?" (2023)
- **HDT:** He et al., "Hierarchical Document Transformer" (COLM 2024)
- **Atlas:** Multi-Scale Attention for Long Context Image Modeling (2025)
- **SpaceByte/H-Net:** Hierarchical byte-level language models (2024)
- **Mamba:** Gu & Dao, "Linear-Time Sequence Modeling with Selective State Spaces" (2023)
- **SwiGLU:** Shazeer, "GLU Variants Improve Transformer" (2020)
