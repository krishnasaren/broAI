
"""
================================================================================
 MyAI — config.py
 Central configuration. Windows + Linux + Mac + CPU + CUDA + MPS compatible.
================================================================================
"""
from __future__ import annotations
import os, json
from dataclasses import dataclass, field
from typing import List, Optional
import torch


@dataclass
class ModelConfig:
    vocab_size:        int   = 8000
    hidden_dim:        int   = 256
    num_layers:        int   = 6
    num_heads:         int   = 4
    num_kv_heads:      int   = 4
    ffn_multiplier:    float = 2.667
    max_seq_len:       int   = 512
    rope_theta:        float = 10000.0
    norm_eps:          float = 1e-5
    dropout:           float = 0.0
    tie_embeddings:    bool  = True
    initializer_range: float = 0.02
    pad_token_id:      int   = 0
    bos_token_id:      int   = 1
    eos_token_id:      int   = 2
    unk_token_id:      int   = 3

    def ffn_hidden_dim(self) -> int:
        raw = int(self.hidden_dim * self.ffn_multiplier)
        return (raw + 255) & ~255

    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ModelConfig":
        with open(path) as f:
            d = json.load(f)
        return cls(**d)

    def param_count(self) -> int:
        emb = self.vocab_size * self.hidden_dim
        attn = self.num_layers * self.hidden_dim ** 2 * 4
        ffn  = self.num_layers * self.hidden_dim * self.ffn_hidden_dim() * 2
        return emb + attn + ffn


MODEL_SIZES = {
    "nano":   ModelConfig(hidden_dim=256,  num_layers=6,  num_heads=4,  num_kv_heads=4,  max_seq_len=512,  vocab_size=8000),
    "micro":  ModelConfig(hidden_dim=512,  num_layers=8,  num_heads=8,  num_kv_heads=4,  max_seq_len=1024, vocab_size=16000),
    "small":  ModelConfig(hidden_dim=768,  num_layers=12, num_heads=12, num_kv_heads=4,  max_seq_len=2048, vocab_size=32000),
    "medium": ModelConfig(hidden_dim=1024, num_layers=24, num_heads=16, num_kv_heads=8,  max_seq_len=2048, vocab_size=32000),
    "large":  ModelConfig(hidden_dim=2048, num_layers=24, num_heads=16, num_kv_heads=8,  max_seq_len=4096, vocab_size=32000),
    "xl":     ModelConfig(hidden_dim=2560, num_layers=32, num_heads=20, num_kv_heads=8,  max_seq_len=4096, vocab_size=32000),
    "xxl":    ModelConfig(hidden_dim=4096, num_layers=32, num_heads=32, num_kv_heads=8,  max_seq_len=8192, vocab_size=32000),
}


@dataclass
class TrainingConfig:
    output_dir:       str   = "checkpoints"
    data_dir:         str   = "data"
    tokenizer_path:   str   = "tokenizer"
    resume_from:      Optional[str] = None
    batch_size:       int   = 4
    gradient_accum:   int   = 2
    max_seq_len:      int   = 256
    num_workers:      int   = 0        # MUST be 0 on Windows
    learning_rate:    float = 3e-4
    weight_decay:     float = 0.1
    beta1:            float = 0.9
    beta2:            float = 0.95
    epsilon:          float = 1e-8
    max_grad_norm:    float = 1.0
    scheduler:        str   = "cosine"
    warmup_ratio:     float = 0.05    # 5% of total steps → warmup
    total_steps:      int   = 1000
    min_lr_ratio:     float = 0.1
    dtype:            str   = "float32"
    grad_checkpointing: bool = False
    log_interval:     int   = 10
    eval_interval:    int   = 100     # will be auto-clamped to ≤ total_steps
    save_interval:    int   = 200     # will be auto-clamped to ≤ total_steps
    keep_last_n:      int   = 3
    use_wandb:        bool  = False
    wandb_project:    str   = "myai-system"
    mode:             str   = "pretrain"
    seed:             int   = 42

    def warmup_steps(self) -> int:
        return max(10, int(self.total_steps * self.warmup_ratio))

    def effective_eval_interval(self) -> int:
        return min(self.eval_interval, self.total_steps)

    def effective_save_interval(self) -> int:
        return min(self.save_interval, self.total_steps)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class InferenceConfig:
    max_new_tokens:     int   = 512
    temperature:        float = 0.8
    top_p:              float = 0.92
    top_k:              int   = 50
    repetition_penalty: float = 1.15
    do_sample:          bool  = True
    use_kv_cache:       bool  = True
    stream:             bool  = True
    system_prompt:      str   = (
        "You are MyAI, a helpful, accurate, and friendly AI assistant. "
        "Answer questions clearly, use examples when helpful, and be concise."
    )


@dataclass
class ServerConfig:
    host:        str  = "0.0.0.0"
    port:        int  = 8000
    log_level:   str  = "info"
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    api_key:     Optional[str] = None
    max_history: int  = 20
    model_path:  str  = "checkpoints/final"
    device:      str  = "auto"

    def resolve_device(self) -> str:
        if self.device != "auto": return self.device
        if torch.cuda.is_available(): return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available(): return "mps"
        return "cpu"


@dataclass
class RLHFConfig:
    ppo_epochs:      int   = 4
    ppo_clip:        float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef:    float = 0.01
    gae_lambda:      float = 0.95
    gamma:           float = 1.0
    init_kl_coef:    float = 0.2
    target_kl:       float = 6.0
    reward_clip:     float = 10.0
    learning_rate:   float = 1.4e-5
    total_episodes:  int   = 1000


def get_config(size: str = "nano") -> ModelConfig:
    if size not in MODEL_SIZES:
        raise ValueError(f"Unknown size '{size}'. Choose: {list(MODEL_SIZES)}")
    import copy
    return copy.deepcopy(MODEL_SIZES[size])


if __name__ == "__main__":
    print(f"\n{'Name':<10} {'Params':>9}  {'Hidden':>7}  {'Layers':>7}  {'Heads':>6}")
    print("-" * 52)
    for name, cfg in MODEL_SIZES.items():
        p = cfg.param_count() / 1e6
        print(f"{name:<10} {p:>8.1f}M  {cfg.hidden_dim:>7}  {cfg.num_layers:>7}  {cfg.num_heads:>6}")
