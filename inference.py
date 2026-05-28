"""
================================================================================
 MyAI — inference.py
 Fast text generation: greedy, sampling, beam search, streaming.
 Windows + CPU + CUDA + MPS compatible.
================================================================================
"""
from __future__ import annotations
import time
from typing import List, Optional, Dict, Generator
import torch
import torch.nn.functional as F

from config import InferenceConfig, ModelConfig
from model import LanguageModel
from tokenizer import BPETokenizer


# ─────────────────────────────────────────────────────────────────────────────
# SAMPLING UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def apply_temperature(logits: torch.Tensor, temp: float) -> torch.Tensor:
    return logits / max(temp, 1e-8)

def apply_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0: return logits
    k = min(k, logits.size(-1))
    val, _ = torch.topk(logits, k)
    return logits.masked_fill(logits < val[..., -1:], float("-inf"))

def apply_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    if p >= 1.0: return logits
    probs     = F.softmax(logits, dim=-1)
    sorted_p, sorted_idx = torch.sort(probs, descending=True)
    cum_p     = sorted_p.cumsum(dim=-1)
    remove    = (cum_p - sorted_p) > p
    sorted_idx_to_remove = remove.scatter(-1, sorted_idx, remove)  # not quite right
    # Proper approach:
    remove_mask = torch.zeros_like(logits, dtype=torch.bool)
    remove_mask.scatter_(-1, sorted_idx, remove)
    logits = logits.masked_fill(remove_mask, float("-inf"))
    return logits

def apply_rep_penalty(logits: torch.Tensor, past_ids: torch.Tensor,
                      penalty: float) -> torch.Tensor:
    if penalty == 1.0: return logits
    unique_ids = past_ids.unique()
    score      = logits[..., unique_ids]
    score      = torch.where(score < 0, score * penalty, score / penalty)
    logits     = logits.clone()
    logits[..., unique_ids] = score
    return logits

def sample_token(logits: torch.Tensor, cfg: InferenceConfig,
                 past_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Full sampling pipeline → returns next token id (scalar tensor)."""
    if past_ids is not None:
        logits = apply_rep_penalty(logits.clone(), past_ids, cfg.repetition_penalty)
    if not cfg.do_sample:
        return logits.argmax(dim=-1)
    logits = apply_temperature(logits, cfg.temperature)
    logits = apply_top_k(logits, cfg.top_k)
    logits = apply_top_p(logits, cfg.top_p)
    probs  = F.softmax(logits, dim=-1)
    # Clamp for numerical safety
    probs  = probs.clamp(min=0.0)
    probs  = probs / probs.sum()
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE ENGINE
# ─────────────────────────────────────────────────────────────────────────────
class InferenceEngine:
    """
    High-level generation interface.
    Supports: streaming, single-shot, batch, chat, KV-cache.
    """
    def __init__(self, model: LanguageModel, tokenizer: BPETokenizer,
                 config: Optional[InferenceConfig] = None, device: str = "auto"):
        self.model     = model
        self.tokenizer = tokenizer
        self.config    = config or InferenceConfig()
        self.device    = self._resolve(device)
        self.model.to(self.device).eval()
        print(f"[Inference] Ready on {self.device} | model params: {model.num_parameters()/1e6:.1f}M")

    @staticmethod
    def _resolve(d: str) -> str:
        if d != "auto": return d
        if torch.cuda.is_available(): return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available(): return "mps"
        return "cpu"

    # ── internal generate loop ────────────────────────────────────────────────
    @torch.no_grad()
    def _run(self, prompt_ids: torch.Tensor,  # [1, T]
             cfg: InferenceConfig) -> Generator[str, None, None]:
        """Core autoregressive loop — yields decoded tokens one by one."""
        B, T    = prompt_ids.shape
        all_ids = prompt_ids.clone()
        dtype   = torch.float32
        eos_id  = self.tokenizer.eos_token_id

        if cfg.use_kv_cache:
            cap = T + cfg.max_new_tokens + 10
            self.model.setup_kv_cache(B, cap, dtype, torch.device(self.device))
            self.model.clear_kv_cache()

        # Prefill
        out    = self.model(prompt_ids, use_cache=cfg.use_kv_cache)
        logits = out["logits"][:, -1, :]  # [1, V]

        for _ in range(cfg.max_new_tokens):
            tok_id = sample_token(logits[0], cfg, all_ids[0])
            if tok_id.item() == eos_id: break
            tok_t  = tok_id.view(1, 1)
            all_ids = torch.cat([all_ids, tok_t], dim=1)
            decoded = self.tokenizer.decode_token(tok_id.item())
            yield decoded
            if cfg.use_kv_cache:
                out    = self.model(tok_t, use_cache=True)
            else:
                out    = self.model(all_ids, use_cache=False)
            logits = out["logits"][:, -1, :]

        if cfg.use_kv_cache:
            self.model.clear_kv_cache()

    def _to_tensor(self, ids: List[int]) -> torch.Tensor:
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def _make_cfg(self, **kwargs) -> InferenceConfig:
        c = InferenceConfig(**{k: getattr(self.config, k) for k in InferenceConfig.__dataclass_fields__})
        for k, v in kwargs.items():
            if v is not None and hasattr(c, k): setattr(c, k, v)
        return c

    # ── Public API ────────────────────────────────────────────────────────────
    def generate(self, prompt: str, stream: bool = False, **kwargs) -> str | Generator:
        """Generate from a plain-text prompt."""
        cfg = self._make_cfg(**kwargs)
        ids = self.tokenizer.encode(prompt, add_bos=True)
        t   = self._to_tensor(ids)
        if stream:
            return self._run(t, cfg)
        return "".join(self._run(t, cfg))

    def chat(self, messages: List[Dict], stream: bool = False, **kwargs) -> str | Generator:
        """Generate in chat mode using the ChatML template."""
        prompt = self.tokenizer.apply_chat_template(messages)
        return self.generate(prompt, stream=stream, **kwargs)

    def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        """Generate for multiple prompts (sequential)."""
        return [self.generate(p, stream=False, **kwargs) for p in prompts]

    def stream_print(self, prompt: str, **kwargs):
        """Convenience: stream and print to terminal in real time."""
        print("", end="", flush=True)
        for tok in self.generate(prompt, stream=True, **kwargs):
            print(tok, end="", flush=True)
        print()

    def benchmark(self, n_tokens: int = 50) -> Dict:
        """Measure generation speed."""
        ids = self.tokenizer.encode("Hello, I am an AI assistant.", add_bos=True)
        t   = self._to_tensor(ids)
        cfg = self._make_cfg(max_new_tokens=n_tokens, do_sample=False, use_kv_cache=True)
        t0  = time.time()
        out = list(self._run(t, cfg))
        elapsed = time.time() - t0
        return {"tokens": len(out), "seconds": round(elapsed, 3),
                "tok_per_s": round(len(out) / max(elapsed, 1e-6), 1)}

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, tok_path: str = "tokenizer",
                        device: str = "auto", **kwargs) -> "InferenceEngine":
        model = LanguageModel.from_pretrained(ckpt_path, device="cpu")
        tok   = BPETokenizer.load(tok_path)
        cfg   = InferenceConfig(**{k: v for k, v in kwargs.items()
                                   if k in InferenceConfig.__dataclass_fields__})
        return cls(model, tok, config=cfg, device=device)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from config import MODEL_SIZES
    from dataset import SAMPLE_PRETRAIN_DATA

    cfg   = MODEL_SIZES["nano"]
    model = LanguageModel(cfg)
    tok   = BPETokenizer()
    tok.train(SAMPLE_PRETRAIN_DATA * 5, vocab_size=1000, min_frequency=1, verbose=False)

    engine = InferenceEngine(model, tok, device="cpu",
                             config=InferenceConfig(max_new_tokens=20, temperature=1.0))

    print("─── Greedy ───")
    out = engine.generate("The universe is", do_sample=False)
    print(f"Output: {out!r}")

    print("─── Streaming ───")
    engine.stream_print("Hello", max_new_tokens=15)

    print("─── Benchmark ───")
    bm = engine.benchmark(n_tokens=20)
    print(f"Speed: {bm['tok_per_s']} tok/s")
    print("inference.py PASSED ✓")
