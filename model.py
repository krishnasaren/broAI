"""
================================================================================
 MyAI — model.py
 Production-grade transformer: RMSNorm · RoPE · GQA · SwiGLU · KV-Cache
 Identical to LLaMA-3 / Mistral architecture.
 Windows + CPU + CUDA + MPS compatible.
================================================================================
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
from config import ModelConfig


# ── RMS Normalization ─────────────────────────────────────────────────────────
class RMSNorm(nn.Module):
    """Faster than LayerNorm. Used in LLaMA, Mistral, Gemma."""
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps    = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return norm.type_as(x) * self.weight


# ── Rotary Position Embeddings ────────────────────────────────────────────────
class RotaryEmbedding(nn.Module):
    """RoPE: encodes position by rotating query/key vectors."""
    def __init__(self, dim: int, max_seq: int = 8192, theta: float = 10000.0):
        super().__init__()
        self.dim = dim; self.max_seq = max_seq; self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build(max_seq)

    def _build(self, seq: int):
        t     = torch.arange(seq, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb   = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cache", emb.cos()[None, None], persistent=False)
        self.register_buffer("sin_cache", emb.sin()[None, None], persistent=False)

    def forward(self, seq_len: int, offset: int = 0):
        if seq_len + offset > self.max_seq:
            self.max_seq = seq_len + offset + 512
            self._build(self.max_seq)
        return (self.cos_cache[:, :, offset:offset+seq_len],
                self.sin_cache[:, :, offset:offset+seq_len])


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor,
               cos: torch.Tensor, sin: torch.Tensor):
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    return q, k


# ── KV Cache ─────────────────────────────────────────────────────────────────
class KVCache:
    """Key-value cache for fast autoregressive decoding (10-100× speedup)."""
    def __init__(self, max_batch: int, max_seq: int, n_heads: int, head_dim: int,
                 dtype: torch.dtype, device: torch.device):
        shape = (max_batch, n_heads, max_seq, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.pos = 0

    def update(self, k: torch.Tensor, v: torch.Tensor):
        B, H, T, D = k.shape
        self.k[:B, :, self.pos:self.pos+T] = k
        self.v[:B, :, self.pos:self.pos+T] = v
        self.pos += T
        return self.k[:B, :, :self.pos], self.v[:B, :, :self.pos]

    def reset(self): self.k.zero_(); self.v.zero_(); self.pos = 0


# ── Grouped Query Attention ───────────────────────────────────────────────────
class GroupedQueryAttention(nn.Module):
    """
    GQA: fewer KV heads than Q heads → saves memory, same quality.
    num_kv_heads == num_heads  → standard MHA
    num_kv_heads == 1          → MQA
    1 < num_kv_heads < num_heads → GQA (LLaMA-2/3, Mistral)
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads    = cfg.num_heads
        self.n_kv       = cfg.num_kv_heads
        self.hd         = cfg.head_dim()
        self.n_groups   = self.n_heads // self.n_kv
        self.scale      = self.hd ** -0.5

        H, KH, D = self.n_heads, self.n_kv, cfg.hidden_dim
        self.q_proj = nn.Linear(D, H  * self.hd, bias=False)
        self.k_proj = nn.Linear(D, KH * self.hd, bias=False)
        self.v_proj = nn.Linear(D, KH * self.hd, bias=False)
        self.o_proj = nn.Linear(H * self.hd, D,  bias=False)
        self.rope   = RotaryEmbedding(self.hd, cfg.max_seq_len, cfg.rope_theta)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """Expand KV heads to match Q heads."""
        if self.n_groups == 1: return x
        B, H, T, D = x.shape
        return x[:, :, None].expand(B, H, self.n_groups, T, D).reshape(B, H*self.n_groups, T, D)

    def forward(self, x: torch.Tensor,
                mask:     Optional[torch.Tensor] = None,
                kv_cache: Optional[KVCache]      = None) -> torch.Tensor:
        B, T, _ = x.shape
        offset   = kv_cache.pos if kv_cache else 0

        q = self.q_proj(x).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv,    self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv,    self.hd).transpose(1, 2)

        cos, sin = self.rope(T, offset)
        q, k     = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(k, v)

        k = self._repeat_kv(k)
        v = self._repeat_kv(v)

        # Use PyTorch's built-in scaled_dot_product_attention when available (fast)
        if hasattr(F, "scaled_dot_product_attention"):
            # is_causal only when no cache (full sequence)
            is_causal = kv_cache is None and mask is None
            out = F.scaled_dot_product_attention(q, k, v,
                  attn_mask=mask, is_causal=is_causal, dropout_p=0.0)
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            if kv_cache is None:
                causal = torch.ones(T, k.size(2), dtype=torch.bool, device=x.device).tril()
                attn   = attn.masked_fill(~causal, float("-inf"))
            if mask is not None: attn = attn + mask
            attn = F.softmax(attn, dim=-1)
            out  = attn @ v

        return self.o_proj(out.transpose(1,2).reshape(B, T, -1))


# ── SwiGLU Feed-Forward ───────────────────────────────────────────────────────
class SwiGLU(nn.Module):
    """SwiGLU FFN: output = (Swish(W1·x) ⊙ W3·x) · W2. Better than GELU/ReLU."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        fd = cfg.ffn_hidden_dim()
        self.gate = nn.Linear(cfg.hidden_dim, fd, bias=False)
        self.up   = nn.Linear(cfg.hidden_dim, fd, bias=False)
        self.down = nn.Linear(fd, cfg.hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ── Transformer Block ─────────────────────────────────────────────────────────
class TransformerBlock(nn.Module):
    """Pre-Norm → Attn → Residual → Pre-Norm → FFN → Residual"""
    def __init__(self, cfg: ModelConfig, idx: int):
        super().__init__()
        self.attn      = GroupedQueryAttention(cfg)
        self.ffn       = SwiGLU(cfg)
        self.attn_norm = RMSNorm(cfg.hidden_dim, cfg.norm_eps)
        self.ffn_norm  = RMSNorm(cfg.hidden_dim, cfg.norm_eps)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None,
                kv:   Optional[KVCache]      = None) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), mask=mask, kv_cache=kv)
        x = x + self.ffn (self.ffn_norm(x))
        return x


# ── Language Model ────────────────────────────────────────────────────────────
class LanguageModel(nn.Module):
    """
    Full causal language model.
    Embedding → N×TransformerBlock → RMSNorm → LM Head
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_dim, padding_idx=cfg.pad_token_id)
        self.layers       = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.num_layers)])
        self.norm         = RMSNorm(cfg.hidden_dim, cfg.norm_eps)
        self.lm_head      = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self._kv: Optional[List[KVCache]] = None
        self._gc = False
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        std = self.cfg.initializer_range
        if isinstance(m, nn.Linear):
            torch.nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None: torch.nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            torch.nn.init.normal_(m.weight, 0.0, std)
            if m.padding_idx is not None: m.weight.data[m.padding_idx].zero_()

    def enable_gradient_checkpointing(self): self._gc = True

    def setup_kv_cache(self, max_batch: int, max_seq: int,
                       dtype: torch.dtype, device: torch.device):
        self._kv = [KVCache(max_batch, max_seq, self.cfg.num_kv_heads,
                            self.cfg.head_dim(), dtype, device)
                    for _ in range(self.cfg.num_layers)]

    def clear_kv_cache(self):
        if self._kv:
            for c in self._kv: c.reset()

    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None,
                use_cache: bool = False):
        B, T = input_ids.shape
        h    = self.embed_tokens(input_ids)

        mask = None
        if attention_mask is not None:
            mask = (1.0 - attention_mask[:, None, None, :].float()) * -1e9

        for i, layer in enumerate(self.layers):
            kv = self._kv[i] if (use_cache and self._kv) else None
            if self._gc and self.training:
                h = torch.utils.checkpoint.checkpoint(layer, h, mask, None, use_reentrant=False)
            else:
                h = layer(h, mask=mask, kv=kv)

        h      = self.norm(h)
        logits = self.lm_head(h)
        loss   = None
        if labels is not None:
            sl = logits[..., :-1, :].contiguous()
            lb = labels[..., 1:].contiguous()
            loss = F.cross_entropy(sl.view(-1, self.cfg.vocab_size),
                                   lb.view(-1), ignore_index=-100)
        return {"loss": loss, "logits": logits, "hidden_states": h}

    def num_parameters(self, trainable: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if (not trainable or p.requires_grad))

    def print_summary(self):
        total = self.num_parameters(False)
        train = self.num_parameters(True)
        print(f"\n{'═'*54}")
        print(f"  MyAI Model Summary")
        print(f"{'═'*54}")
        print(f"  Total params:     {total/1e6:>8.2f} M")
        print(f"  Trainable:        {train/1e6:>8.2f} M")
        print(f"  Hidden dim:       {self.cfg.hidden_dim:>8}")
        print(f"  Layers:           {self.cfg.num_layers:>8}")
        print(f"  Attn heads (Q):   {self.cfg.num_heads:>8}")
        print(f"  Attn heads (KV):  {self.cfg.num_kv_heads:>8}")
        print(f"  FFN hidden:       {self.cfg.ffn_hidden_dim():>8}")
        print(f"  Vocab size:       {self.cfg.vocab_size:>8,}")
        print(f"  Max seq len:      {self.cfg.max_seq_len:>8,}")
        print(f"{'═'*54}\n")

    def save_pretrained(self, path: str):
        os.makedirs(path, exist_ok=True)
        self.cfg.save(os.path.join(path, "config.json"))
        torch.save(self.state_dict(), os.path.join(path, "model.pt"))
        print(f"[Model] Saved → {path}")

    @classmethod
    def from_pretrained(cls, path: str, device: str = "cpu") -> "LanguageModel":
        import os
        cfg = ModelConfig.load(os.path.join(path, "config.json"))
        m   = cls(cfg)
        sd  = torch.load(os.path.join(path, "model.pt"),
                         map_location=device, weights_only=True)
        m.load_state_dict(sd)
        m.to(device)
        print(f"[Model] Loaded ← {path}  ({m.num_parameters()/1e6:.1f}M params)")
        return m


# ── Reward Model ──────────────────────────────────────────────────────────────
class RewardModel(nn.Module):
    """Scores (prompt + response) pairs for RLHF reward model training."""
    def __init__(self, backbone: LanguageModel):
        super().__init__()
        self.backbone   = backbone
        self.value_head = nn.Linear(backbone.cfg.hidden_dim, 1, bias=False)
        nn.init.normal_(self.value_head.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        out    = self.backbone(input_ids, attention_mask=attention_mask)
        hidden = out["hidden_states"]
        if attention_mask is not None:
            lengths     = attention_mask.sum(-1) - 1
            last_hidden = hidden[torch.arange(hidden.size(0)), lengths]
        else:
            last_hidden = hidden[:, -1, :]
        return self.value_head(last_hidden).squeeze(-1)


import os  # needed for save_pretrained


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from config import MODEL_SIZES
    cfg   = MODEL_SIZES["nano"]
    model = LanguageModel(cfg)
    model.print_summary()

    ids  = torch.randint(0, cfg.vocab_size, (2, 32))
    lbls = ids.clone()
    out  = model(ids, labels=lbls)
    print(f"Loss:   {out['loss'].item():.4f}")
    print(f"Logits: {out['logits'].shape}")

    rm = RewardModel(LanguageModel(cfg))
    r  = rm(ids)
    print(f"Rewards: {r.shape} → {r.tolist()}")
    print("model.py tests PASSED ✓")


# ── Value Model (for PPO critic) ──────────────────────────────────────────────
class ValueModel(nn.Module):
    """Critic model for PPO — estimates expected future reward per token."""
    def __init__(self, backbone: LanguageModel):
        super().__init__()
        self.backbone   = backbone
        self.value_head = nn.Linear(backbone.cfg.hidden_dim, 1, bias=False)
        nn.init.zeros_(self.value_head.weight)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        out    = self.backbone(input_ids, attention_mask=attention_mask)
        hidden = out["hidden_states"]                    # [B, T, D]
        return self.value_head(hidden).squeeze(-1)       # [B, T]
