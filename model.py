"""
Multiscale Transformer for Language Modeling
Inspired by multigrid methods in CFD.
Target: ~30M parameters for TinyStories experiments.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


@dataclass
class MultiscaleConfig:
    vocab_size: int = 10_000
    d_model: int = 384
    d_ff_mult: float = 2.667
    n_fine_layers_pre: int = 4
    n_fine_layers_post: int = 4
    n_fine_heads: int = 6
    fine_window_size: int = 64
    n_coarse_layers: int = 3
    n_coarse_heads: int = 6
    pool_stride: int = 16
    pool_method: str = 'learned'
    n_vcycles: int = 1
    dropout: float = 0.0
    max_seq_len: int = 512
    norm_eps: float = 1e-6
    use_swiglu: bool = True


@dataclass
class BaselineConfig:
    vocab_size: int = 10_000
    d_model: int = 384
    d_ff_mult: float = 2.667
    n_layers: int = 12
    n_heads: int = 6
    dropout: float = 0.0
    max_seq_len: int = 512
    norm_eps: float = 1e-6
    use_swiglu: bool = True


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len=2048, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        t = torch.arange(max_seq_len, dtype=inv_freq.dtype)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer('cos_cached', emb.cos()[None, None, :, :])
        self.register_buffer('sin_cached', emb.sin()[None, None, :, :])

    def forward(self, seq_len):
        return self.cos_cached[:, :, :seq_len, :], self.sin_cached[:, :, :seq_len, :]


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(q, k, cos, sin):
    q = (q * cos) + (rotate_half(q) * sin)
    k = (k * cos) + (rotate_half(k) * sin)
    return q, k


class CausalSelfAttention(nn.Module):
    """Full causal self-attention (for coarse scale / baseline)."""
    def __init__(self, d_model, n_heads, max_seq_len, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.rope = RotaryEmbedding(self.d_head, max_seq_len)

    def forward(self, x, pos_offset=0):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cos, sin = self.rope(T + pos_offset)
        cos = cos[:, :, pos_offset:pos_offset + T, :]
        sin = sin[:, :, pos_offset:pos_offset + T, :]
        q, k = apply_rotary_emb(q, k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
            dropout_p=self.dropout.p if self.training else 0.0)
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.out(y)


class LocalCausalAttention(nn.Module):
    """Sliding window causal attention (fine scale)."""
    def __init__(self, d_model, n_heads, window_size, max_seq_len, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_model = d_model
        self.window_size = window_size
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.rope = RotaryEmbedding(self.d_head, max_seq_len)

    def forward(self, x, pos_offset=0):
        B, T, C = x.shape
        W = self.window_size
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cos, sin = self.rope(T + pos_offset)
        cos = cos[:, :, pos_offset:pos_offset + T, :]
        sin = sin[:, :, pos_offset:pos_offset + T, :]
        q, k = apply_rotary_emb(q, k, cos, sin)

        # Sliding window causal mask: position i attends to max(0, i-W+1)..i
        diff = torch.arange(T, device=x.device).unsqueeze(1) - torch.arange(T, device=x.device).unsqueeze(0)
        window_mask = (diff >= 0) & (diff < W)
        attn_bias = torch.zeros(T, T, dtype=q.dtype, device=x.device)
        attn_bias.masked_fill_(~window_mask, float('-inf'))

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias,
            dropout_p=self.dropout.p if self.training else 0.0)
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.out(y)


class TransformerLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, max_seq_len,
                 dropout=0.0, use_swiglu=True, local_window=None):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        if local_window is not None:
            self.attn = LocalCausalAttention(d_model, n_heads, local_window,
                                             max_seq_len, dropout)
        else:
            self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, dropout)
        if use_swiglu:
            self.ffn = SwiGLU(d_model, d_ff, dropout)
        else:
            d_ff_full = int(d_model * 4)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff_full, bias=False),
                nn.GELU(),
                nn.Linear(d_ff_full, d_model, bias=False),
                nn.Dropout(dropout),
            )

    def forward(self, x, pos_offset=0):
        x = x + self.attn(self.norm1(x), pos_offset)
        x = x + self.ffn(self.norm2(x))
        return x


class LearnedPooling(nn.Module):
    """RESTRICTION: token-level -> sentence-level (fine -> coarse grid)."""
    def __init__(self, d_model, stride, method='learned'):
        super().__init__()
        self.stride = stride
        self.method = method
        if method == 'learned':
            self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            self.pool_kv = nn.Linear(d_model, 2 * d_model, bias=False)
            self.pool_out = nn.Linear(d_model, d_model, bias=False)
            self.pool_norm = RMSNorm(d_model)

    def forward(self, x):
        B, T, D = x.shape
        S = self.stride
        pad_len = (S - T % S) % S
        if pad_len > 0:
            x_padded = F.pad(x, (0, 0, 0, pad_len))
        else:
            x_padded = x
        n_chunks = (T + pad_len) // S

        if self.method == 'mean':
            chunks = x_padded.reshape(B, n_chunks, S, D)
            coarse = chunks.mean(dim=2)
        else:
            chunks = x_padded.reshape(B * n_chunks, S, D)
            chunks = self.pool_norm(chunks)
            q = self.pool_query.expand(B * n_chunks, 1, D)
            kv = self.pool_kv(chunks).reshape(B * n_chunks, S, 2, D)
            k, v = kv.unbind(dim=2)
            attn = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(D)
            attn = F.softmax(attn, dim=-1)
            pooled = torch.bmm(attn, v)
            coarse = self.pool_out(pooled.reshape(B, n_chunks, D))
        return coarse, T


class LearnedUnpooling(nn.Module):
    """PROLONGATION: sentence-level -> token-level (coarse -> fine grid)."""
    def __init__(self, d_model, stride):
        super().__init__()
        self.stride = stride
        self.gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model, bias=False),
            nn.Sigmoid(),
        )
        self.fuse_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm = RMSNorm(d_model)

    def forward(self, fine, coarse, original_len):
        B, T, D = fine.shape
        S = self.stride
        # Causal shift: fine chunk i receives coarse[i-1] (not coarse[i])
        # so no position sees future tokens through the coarse path
        shifted = torch.cat([
            torch.zeros(B, 1, D, device=coarse.device, dtype=coarse.dtype),
            coarse[:, :-1, :]
        ], dim=1)
        coarse_expanded = shifted.unsqueeze(2).expand(-1, -1, S, -1)
        coarse_expanded = coarse_expanded.reshape(B, -1, D)[:, :T, :]
        combined = torch.cat([fine, coarse_expanded], dim=-1)
        gate = self.gate(combined)
        fused = self.fuse_proj(combined)
        return fine + gate * self.norm(fused)


class MultiscaleTransformer(nn.Module):
    """
    V-cycle architecture:
    Fine(pre) -> RESTRICT -> Coarse -> PROLONGATE -> Fine(post) -> LM head

    With n_vcycles > 1, the cycle repeats (W-cycle / iterative refinement).
    """
    def __init__(self, config: MultiscaleConfig):
        super().__init__()
        self.config = config
        d_ff = int(config.d_model * config.d_ff_mult)
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)

        self.fine_pre = nn.ModuleList([
            TransformerLayer(config.d_model, config.n_fine_heads, d_ff,
                config.max_seq_len, config.dropout, config.use_swiglu,
                local_window=config.fine_window_size)
            for _ in range(config.n_fine_layers_pre)
        ])
        self.pool = LearnedPooling(config.d_model, config.pool_stride,
                                   config.pool_method)
        coarse_max_len = config.max_seq_len // config.pool_stride + 1
        self.coarse_layers = nn.ModuleList([
            TransformerLayer(config.d_model, config.n_coarse_heads, d_ff,
                coarse_max_len, config.dropout, config.use_swiglu,
                local_window=None)
            for _ in range(config.n_coarse_layers)
        ])
        self.unpool = LearnedUnpooling(config.d_model, config.pool_stride)
        self.fine_post = nn.ModuleList([
            TransformerLayer(config.d_model, config.n_fine_heads, d_ff,
                config.max_seq_len, config.dropout, config.use_swiglu,
                local_window=config.fine_window_size)
            for _ in range(config.n_fine_layers_post)
        ])
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        for _cycle in range(self.config.n_vcycles):
            for layer in self.fine_pre:
                x = layer(x)
            fine_residual = x
            coarse, orig_len = self.pool(x)
            for layer in self.coarse_layers:
                coarse = layer(coarse)
            x = self.unpool(fine_residual, coarse, orig_len)
            for layer in self.fine_post:
                x = layer(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-1)
        return logits, loss

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class BaselineTransformer(nn.Module):
    """Standard GPT-2 style transformer."""
    def __init__(self, config: BaselineConfig):
        super().__init__()
        self.config = config
        d_ff = int(config.d_model * config.d_ff_mult)
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([
            TransformerLayer(config.d_model, config.n_heads, d_ff,
                config.max_seq_len, config.dropout, config.use_swiglu,
                local_window=None)
            for _ in range(config.n_layers)
        ])
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-1)
        return logits, loss

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LocalOnlyTransformer(nn.Module):
    """Ablation: local-only attention, no global context."""
    def __init__(self, config: BaselineConfig, window_size=64):
        super().__init__()
        self.config = config
        d_ff = int(config.d_model * config.d_ff_mult)
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([
            TransformerLayer(config.d_model, config.n_heads, d_ff,
                config.max_seq_len, config.dropout, config.use_swiglu,
                local_window=window_size)
            for _ in range(config.n_layers)
        ])
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-1)
        return logits, loss

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == '__main__':
    print("=" * 60)
    print("PARAMETER COUNTS AND FORWARD PASS TEST")
    print("=" * 60)

    ms_config = MultiscaleConfig()
    ms_model = MultiscaleTransformer(ms_config)
    print(f"\nMultiscale: {ms_model.count_parameters():,} "
          f"({ms_model.count_parameters()/1e6:.1f}M)")

    bl_config = BaselineConfig()
    bl_model = BaselineTransformer(bl_config)
    print(f"Baseline:   {bl_model.count_parameters():,} "
          f"({bl_model.count_parameters()/1e6:.1f}M)")

    lo_model = LocalOnlyTransformer(bl_config, window_size=64)
    print(f"Local-only: {lo_model.count_parameters():,} "
          f"({lo_model.count_parameters()/1e6:.1f}M)")

    # Forward pass test
    B, T = 2, 256
    idx = torch.randint(0, ms_config.vocab_size, (B, T))
    tgt = torch.randint(0, ms_config.vocab_size, (B, T))

    print(f"\nForward pass (B={B}, T={T}):")
    logits, loss = ms_model(idx, tgt)
    print(f"  Multiscale: logits {logits.shape}, loss {loss.item():.4f}")
    logits, loss = bl_model(idx, tgt)
    print(f"  Baseline:   logits {logits.shape}, loss {loss.item():.4f}")
    logits, loss = lo_model(idx, tgt)
    print(f"  Local-only: logits {logits.shape}, loss {loss.item():.4f}")

    # Compute comparison
    W = ms_config.fine_window_size
    S = ms_config.pool_stride
    n_fine = ms_config.n_fine_layers_pre + ms_config.n_fine_layers_post
    n_coarse = ms_config.n_coarse_layers
    T_coarse = T // S
    fine_cost = n_fine * T * W
    coarse_cost = n_coarse * T_coarse * T_coarse
    baseline_cost = bl_config.n_layers * T * T

    print(f"\nAttention cost (seq_len={T}):")
    print(f"  Multiscale: {fine_cost + coarse_cost:>10,}  "
          f"(fine={fine_cost:,} + coarse={coarse_cost:,})")
    print(f"  Baseline:   {baseline_cost:>10,}")
    print(f"  Speedup:    {baseline_cost / (fine_cost + coarse_cost):.1f}x")
