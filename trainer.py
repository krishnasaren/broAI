
"""
================================================================================
 MyAI — trainer.py   (FIXED)
 Fixes:
  1. Checkpoint NOW saves config.json alongside model.pt
  2. eval/save intervals auto-clamped to <= total_steps (no more never-saving)
  3. Vocab size synced from tokenizer to model config BEFORE training
  4. Val dataset guaranteed >= 1 chunk
  5. NaN-safe SFT loss
  6. Windows-safe (num_workers=0)
================================================================================
"""
from __future__ import annotations
import os, sys, math, time, json, shutil, logging
from pathlib import Path
from typing import Optional, Dict, List
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader

from config import ModelConfig, TrainingConfig
from model import LanguageModel, RewardModel
from tokenizer import BPETokenizer
from dataset import (PreTrainDataset, SFTDataset, PreferenceDataset,
                     pretrain_collate, sft_collate, preference_collate,
                     create_sample_data, SAMPLE_PRETRAIN_DATA)

logging.basicConfig(format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger("trainer")


# ─────────────────────────────────────────────────────────────────────────────
# LR SCHEDULER
# ─────────────────────────────────────────────────────────────────────────────
def cosine_lr(step, warmup, total, min_r=0.1):
    if step < warmup: return step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return min_r + (1 - min_r) * 0.5 * (1 + math.cos(math.pi * p))

def build_scheduler(name, optimizer, warmup, total, min_r):
    fn = {"cosine":   lambda s: cosine_lr(s, warmup, total, min_r),
          "linear":   lambda s: max(min_r, 1.0 - max(0, s-warmup)/max(1,total-warmup)),
          "constant": lambda s: 1.0}.get(name, lambda s: cosine_lr(s, warmup, total, min_r))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT MANAGER — saves config.json so server can load model
# ─────────────────────────────────────────────────────────────────────────────
class CheckpointManager:
    def __init__(self, directory: str, keep_last: int = 3):
        self.dir  = Path(directory)
        self.keep = keep_last
        self.saved: List[Path] = []
        self.dir.mkdir(parents=True, exist_ok=True)

    def save(self, state: Dict, step: int, model_cfg: ModelConfig,
             is_best: bool = False) -> Path:
        p = self.dir / f"step_{step:07d}"
        p.mkdir(exist_ok=True)

        # Save model weights
        torch.save(state["model"], p / "model.pt")
        # ✅ FIX: Save model config (so server can load it!)
        model_cfg.save(str(p / "config.json"))
        # Save optimizer + scheduler for resuming
        torch.save(state["optimizer"], p / "optimizer.pt")
        torch.save(state["scheduler"], p / "scheduler.pt")
        # Save meta info
        with open(p / "meta.json", "w") as f:
            json.dump({"step": step, "loss": state.get("loss", 9999),
                       "vocab_size": model_cfg.vocab_size}, f, indent=2)

        if is_best:
            best = self.dir / "best"
            if best.exists(): shutil.rmtree(best)
            shutil.copytree(p, best)
            # ✅ Also copy as "final" (the name server looks for by default)
            final = self.dir / "final"
            if final.exists(): shutil.rmtree(final)
            shutil.copytree(p, final)
            log.info(f"[Checkpoint] ★ Best saved → {best}")

        self.saved.append(p)
        log.info(f"[Checkpoint] Saved step {step} → {p}")
        while len(self.saved) > self.keep:
            old = self.saved.pop(0)
            if old.exists(): shutil.rmtree(old)
        return p

    def load(self, path: Optional[str] = None) -> Optional[Dict]:
        if path:
            p = Path(path)
        else:
            ckpts = sorted(self.dir.glob("step_*"))
            if not ckpts:
                # Try best or final
                for name in ("best", "final"):
                    candidate = self.dir / name
                    if candidate.exists() and (candidate / "model.pt").exists():
                        p = candidate; break
                else:
                    return None
            else:
                p = ckpts[-1]

        if not p.exists() or not (p / "model.pt").exists():
            log.warning(f"[Checkpoint] Not found or incomplete: {p}"); return None

        state = {
            "model":     torch.load(p / "model.pt", weights_only=True, map_location="cpu"),
            "optimizer": torch.load(p / "optimizer.pt", weights_only=True, map_location="cpu") if (p/"optimizer.pt").exists() else None,
            "scheduler": torch.load(p / "scheduler.pt", weights_only=True, map_location="cpu") if (p/"scheduler.pt").exists() else None,
        }
        if (p / "meta.json").exists():
            with open(p / "meta.json") as f: state.update(json.load(f))
        log.info(f"[Checkpoint] Loaded ← {p}  (step={state.get('step',0)})")
        return state


# ─────────────────────────────────────────────────────────────────────────────
# BASE TRAINER
# ─────────────────────────────────────────────────────────────────────────────
class BaseTrainer:
    def __init__(self, model: nn.Module, cfg: TrainingConfig, model_cfg: ModelConfig,
                 device: str = "auto"):
        self.cfg       = cfg
        self.model_cfg = model_cfg
        self.device    = self._resolve(device)
        self.model     = model.to(self.device)
        self.ckpt      = CheckpointManager(cfg.output_dir, cfg.keep_last_n)
        if torch.cuda.device_count() > 1:
            self.model = nn.DataParallel(self.model)
            log.info(f"[Trainer] DataParallel × {torch.cuda.device_count()} GPUs")
        self.use_amp   = (cfg.dtype in ("float16","bfloat16") and self.device=="cuda")
        self.amp_dtype = getattr(torch, cfg.dtype) if self.use_amp else torch.float32
        self.scaler    = torch.cuda.amp.GradScaler(
            enabled=(self.use_amp and cfg.dtype=="float16"))

    @staticmethod
    def _resolve(d):
        if d != "auto": return d
        if torch.cuda.is_available(): return "cuda"
        if hasattr(torch.backends,"mps") and torch.backends.mps.is_available(): return "mps"
        return "cpu"

    def _optimizer(self, model):
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            if p.ndim <= 1 or any(x in n for x in ("bias","norm","embed")):
                no_decay.append(p)
            else: decay.append(p)
        groups = [{"params": decay,    "weight_decay": self.cfg.weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}]
        return optim.AdamW(groups, lr=self.cfg.learning_rate,
                           betas=(self.cfg.beta1, self.cfg.beta2), eps=self.cfg.epsilon)

    def _log(self, d, step):
        parts = "  ".join(f"{k}={v:.5f}" for k, v in d.items())
        log.info(f"[step {step:>7,}]  {parts}")

    def _autocast(self):
        if self.use_amp:
            return torch.autocast(device_type="cuda", dtype=self.amp_dtype)
        import contextlib; return contextlib.nullcontext()

    def _base_model(self):
        return self.model.module if hasattr(self.model, "module") else self.model


# ─────────────────────────────────────────────────────────────────────────────
# PRE-TRAINER
# ─────────────────────────────────────────────────────────────────────────────
class PreTrainer(BaseTrainer):
    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        model  = self.model
        opt    = self._optimizer(model)
        warmup = self.cfg.warmup_steps()
        sched  = build_scheduler(self.cfg.scheduler, opt, warmup,
                                 self.cfg.total_steps, self.cfg.min_lr_ratio)

        # ✅ FIX: Clamp intervals to never exceed total_steps
        eval_every = min(self.cfg.eval_interval, self.cfg.total_steps)
        save_every = min(self.cfg.save_interval, self.cfg.total_steps)
        log_every  = min(self.cfg.log_interval,  self.cfg.total_steps)

        step = 0; best_val = float("inf"); loss_acc = 0.0
        if self.cfg.grad_checkpointing:
            self._base_model().enable_gradient_checkpointing()

        # Resume
        if self.cfg.resume_from:
            s = self.ckpt.load(self.cfg.resume_from)
            if s:
                self._base_model().load_state_dict(s["model"]); step = s.get("step", 0)
                if s.get("optimizer"): opt.load_state_dict(s["optimizer"])
                if s.get("scheduler"): sched.load_state_dict(s["scheduler"])

        log.info(f"[PreTrainer] {step} → {self.cfg.total_steps} steps | device={self.device} | eval_every={eval_every}")
        model.train()
        train_iter = iter(train_loader)

        while step < self.cfg.total_steps:
            opt.zero_grad()
            for _ in range(self.cfg.gradient_accum):
                try:   batch = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader); batch = next(train_iter)
                ids  = batch["input_ids"].to(self.device)
                lbls = batch["labels"].to(self.device)
                with self._autocast():
                    out  = model(ids, labels=lbls)
                    loss = out["loss"] / self.cfg.gradient_accum
                self.scaler.scale(loss).backward()
                loss_acc += loss.item()

            self.scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.max_grad_norm)
            self.scaler.step(opt); self.scaler.update(); sched.step()
            step += 1

            if step % log_every == 0:
                self._log({"train_loss": loss_acc, "lr": sched.get_last_lr()[0],
                           "grad_norm": gn.item()}, step)
                loss_acc = 0.0

            if step % eval_every == 0 or step == self.cfg.total_steps:
                vl      = self._eval(model, val_loader)
                is_best = vl < best_val
                if is_best: best_val = vl
                self._log({"val_loss": vl, "val_ppl": math.exp(min(vl,20))}, step)

            if step % save_every == 0 or step == self.cfg.total_steps:
                vl_for_save = best_val
                self.ckpt.save(
                    {"model":     self._base_model().state_dict(),
                     "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(),
                     "loss":      vl_for_save},
                    step, self.model_cfg,
                    is_best=(step % eval_every == 0 and vl_for_save < float("inf")))

        log.info("[PreTrainer] Done!")

    @torch.no_grad()
    def _eval(self, model, val_loader):
        model.eval()
        t, n = 0.0, 0
        for batch in val_loader:
            ids = batch["input_ids"].to(self.device)
            lbl = batch["labels"].to(self.device)
            with self._autocast():
                out = model(ids, labels=lbl)
            t += out["loss"].item(); n += 1
        model.train()
        return t / max(1, n)


# ─────────────────────────────────────────────────────────────────────────────
# SFT TRAINER
# ─────────────────────────────────────────────────────────────────────────────
class SFTTrainer(BaseTrainer):
    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        model = self.model
        opt   = self._optimizer(model)
        warmup = self.cfg.warmup_steps()
        sched  = build_scheduler(self.cfg.scheduler, opt, warmup,
                                 self.cfg.total_steps, self.cfg.min_lr_ratio)
        eval_every = min(self.cfg.eval_interval, self.cfg.total_steps)
        save_every = min(self.cfg.save_interval, self.cfg.total_steps)
        log_every  = min(self.cfg.log_interval,  self.cfg.total_steps)
        step = 0; best_val = float("inf")
        log.info(f"[SFTTrainer] {len(train_loader.dataset)} samples | {self.cfg.total_steps} steps")
        model.train()

        while step < self.cfg.total_steps:
            for batch in train_loader:
                if step >= self.cfg.total_steps: break
                ids  = batch["input_ids"].to(self.device)
                lbls = batch["labels"].to(self.device)
                mask = batch.get("attention_mask")
                if mask is not None: mask = mask.to(self.device)
                opt.zero_grad()
                with self._autocast():
                    out  = model(ids, attention_mask=mask, labels=lbls)
                    loss = out["loss"]
                # ✅ FIX: Skip NaN/None loss (all-masked batches)
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    step += 1; sched.step(); continue
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.max_grad_norm)
                self.scaler.step(opt); self.scaler.update(); sched.step()
                step += 1

                if step % log_every == 0:
                    self._log({"sft_loss": loss.item(), "lr": sched.get_last_lr()[0]}, step)
                if step % eval_every == 0 or step == self.cfg.total_steps:
                    vl = self._eval(model, val_loader)
                    is_best = vl < best_val
                    if is_best: best_val = vl
                    self._log({"sft_val_loss": vl}, step)
                if step % save_every == 0 or step == self.cfg.total_steps:
                    self.ckpt.save(
                        {"model":     self._base_model().state_dict(),
                         "optimizer": opt.state_dict(),
                         "scheduler": sched.state_dict(),
                         "loss":      best_val},
                        step, self.model_cfg, is_best=(step % eval_every == 0))
        log.info("[SFTTrainer] Done!")

    @torch.no_grad()
    def _eval(self, model, val_loader):
        model.eval(); t, n = 0.0, 0
        for batch in val_loader:
            ids  = batch["input_ids"].to(self.device)
            lbls = batch["labels"].to(self.device)
            mask = batch.get("attention_mask")
            if mask is not None: mask = mask.to(self.device)
            with self._autocast():
                out = model(ids, attention_mask=mask, labels=lbls)
            if out["loss"] is not None and not torch.isnan(out["loss"]):
                t += out["loss"].item(); n += 1
        model.train()
        return t / max(1, n)


# ─────────────────────────────────────────────────────────────────────────────
# REWARD TRAINER
# ─────────────────────────────────────────────────────────────────────────────
class RewardTrainer(BaseTrainer):
    def __init__(self, rm: RewardModel, cfg: TrainingConfig, model_cfg: ModelConfig,
                 device="auto"):
        super().__init__(rm, cfg, model_cfg, device)
        self.rm = self.model

    def train(self, loader: DataLoader):
        opt   = self._optimizer(self.rm)
        warmup = self.cfg.warmup_steps()
        sched  = build_scheduler("cosine", opt, warmup, self.cfg.total_steps, 0.1)
        log_every = min(self.cfg.log_interval, self.cfg.total_steps)
        step = 0; self.rm.train()
        log.info(f"[RewardTrainer] Training reward model for {self.cfg.total_steps} steps")
        while step < self.cfg.total_steps:
            for batch in loader:
                if step >= self.cfg.total_steps: break
                ci  = batch["chosen_input_ids"].to(self.device)
                cm  = batch["chosen_mask"].to(self.device)
                ri  = batch["rejected_input_ids"].to(self.device)
                rm_ = batch["rejected_mask"].to(self.device)
                opt.zero_grad()
                with self._autocast():
                    rc = self.rm(ci, cm); rr = self.rm(ri, rm_)
                    loss = -torch.nn.functional.logsigmoid(rc - rr).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.rm.parameters(), self.cfg.max_grad_norm)
                opt.step(); sched.step(); step += 1
                if step % log_every == 0:
                    acc = (rc > rr).float().mean().item()
                    self._log({"reward_loss": loss.item(), "accuracy": acc}, step)
        self.ckpt.save({"model":     self._base_model().state_dict(),
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(), "loss": 0.0},
                       self.cfg.total_steps, self.model_cfg, is_best=True)
        log.info("[RewardTrainer] Done!")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def run_training(model_size="nano", mode="pretrain", data_dir="data",
                 output_dir="checkpoints", resume_from=None, device="auto",
                 batch_size=4, total_steps=1000, learning_rate=3e-4,
                 seq_len=256, gradient_accum=2):
    """
    Complete training entry point.
    ✅ Vocab size is synced from tokenizer → model config automatically.
    ✅ Checkpoints always saved at end of training.
    ✅ config.json saved alongside model.pt so server can load.
    """
    from config import MODEL_SIZES
    import copy
    torch.manual_seed(42)

    # ── Sample data ──
    if not os.path.exists("data"):
        create_sample_data(data_dir)

    # ── Tokenizer ──
    tok_path = "tokenizer"
    if Path(tok_path).exists() and (Path(tok_path)/"vocab.json").exists():
        tok = BPETokenizer.load(tok_path)
    else:
        log.info("[Training] Tokenizer not found — training new tokenizer...")
        tok = BPETokenizer()
        # Use more data for better tokenizer
        all_texts = SAMPLE_PRETRAIN_DATA * 30
        # Also include any data files
        dp = Path(data_dir)
        if dp.exists():
            for f in dp.rglob("*.txt"):
                try: all_texts.append(f.read_text(encoding="utf-8", errors="replace"))
                except: pass
        tok.train(all_texts, vocab_size=8000, min_frequency=1, verbose=True)
        tok.save(tok_path)

    # ✅ FIX: Model vocab_size MUST match tokenizer vocab_size
    mcfg = copy.deepcopy(MODEL_SIZES[model_size])
    mcfg.vocab_size = tok.vocab_size   # ← KEY FIX: sync vocab
    log.info(f"[Training] Model vocab_size synced to tokenizer: {tok.vocab_size}")

    # ── Training config ──
    warmup_steps = max(10, int(total_steps * 0.05))
    eval_every   = max(10, total_steps // 10)
    save_every   = max(20, total_steps // 5)

    tcfg = TrainingConfig(
        output_dir=output_dir, data_dir=data_dir, resume_from=resume_from,
        batch_size=batch_size, total_steps=total_steps,
        learning_rate=learning_rate, max_seq_len=seq_len,
        gradient_accum=gradient_accum,
        num_workers=0,  # Windows-safe
        eval_interval=eval_every, save_interval=save_every,
        log_interval=max(5, total_steps // 50),
        mode=mode,
    )

    model = LanguageModel(mcfg)
    model.print_summary()

    log.info(f"[Training] Mode={mode} | Steps={total_steps} | Batch={batch_size} | SeqLen={seq_len}")
    log.info(f"[Training] eval_every={eval_every} | save_every={save_every} | warmup={warmup_steps}")

    def make_loader(ds, col_fn, shuffle=True):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                         num_workers=0, collate_fn=col_fn, pin_memory=False)

    if mode == "pretrain":
        tr  = PreTrainDataset(data_dir, tok, seq_len, "train")
        vl  = PreTrainDataset(data_dir, tok, seq_len, "val")
        col = lambda b: pretrain_collate(b, tok.pad_token_id)
        trainer = PreTrainer(model, tcfg, mcfg, device)
        trainer.train(make_loader(tr, col), make_loader(vl, col, False))

    elif mode == "sft":
        sft_p = Path(data_dir) / "sft.jsonl"
        col   = lambda b: sft_collate(b, tok.pad_token_id)
        tr    = SFTDataset(str(sft_p), tok, seq_len, "train")
        vl    = SFTDataset(str(sft_p), tok, seq_len, "val")
        trainer = SFTTrainer(model, tcfg, mcfg, device)
        trainer.train(make_loader(tr, col), make_loader(vl, col, False))

    elif mode == "reward":
        pref_p = Path(data_dir) / "preferences.jsonl"
        col    = lambda b: preference_collate(b, tok.pad_token_id)
        pds    = PreferenceDataset(str(pref_p), tok, seq_len)
        rm     = RewardModel(model)
        trainer = RewardTrainer(rm, tcfg, mcfg, device)
        trainer.train(make_loader(pds, col))

    log.info(f"[Training] Complete! Checkpoints saved to: {output_dir}/")
    log.info(f"[Training] Load model: python cli.py --checkpoint {output_dir}/final")
    log.info(f"[Training] Web server: python scripts/pipeline.py --step serve --model-path {output_dir}/final")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="MyAI Trainer")
    p.add_argument("--model",    default="nano",     choices=["nano","micro","small","medium","large","xl","xxl"])
    p.add_argument("--mode",     default="pretrain", choices=["pretrain","sft","reward"])
    p.add_argument("--data",     default="data")
    p.add_argument("--output",   default="checkpoints")
    p.add_argument("--steps",    default=1000,  type=int)
    p.add_argument("--batch",    default=4,     type=int)
    p.add_argument("--lr",       default=3e-4,  type=float)
    p.add_argument("--seq-len",  default=256,   type=int)
    p.add_argument("--resume",   default=None)
    p.add_argument("--device",   default="auto")
    a = p.parse_args()
    run_training(model_size=a.model, mode=a.mode, data_dir=a.data, output_dir=a.output,
                 total_steps=a.steps, batch_size=a.batch, learning_rate=a.lr,
                 seq_len=a.seq_len, resume_from=a.resume, device=a.device)
