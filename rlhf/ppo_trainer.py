"""
================================================================================
 MyAI — rlhf/ppo_trainer.py
 RLHF via PPO (Proximal Policy Optimization).
 This is the same technique used by ChatGPT, Claude, and Gemini.

 Pipeline:
   1. Policy model  → the SFT-trained LM we want to improve
   2. Reference     → frozen SFT copy (KL penalty anchor)
   3. Reward model  → scores each response
   4. Value model   → estimates future reward (critic)
   5. PPO update    → clipped surrogate + value loss + entropy bonus

 Windows-safe: no multiprocessing, runs on CPU or GPU.
================================================================================
"""
from __future__ import annotations
import sys, copy, math, random, logging, os
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

sys.path.insert(0, str(Path(__file__).parent.parent))
from model import LanguageModel, RewardModel, ValueModel
from tokenizer import BPETokenizer
from config import RLHFConfig

log = logging.getLogger("ppo")
logging.basicConfig(format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIENCE BUFFER
# ─────────────────────────────────────────────────────────────────────────────
class Experience:
    """Single rollout experience."""
    __slots__ = ["prompt_ids","response_ids","log_probs","rewards","values","advantages","returns"]
    def __init__(self, prompt_ids, response_ids, log_probs, rewards, values):
        self.prompt_ids   = prompt_ids    # [T_p]
        self.response_ids = response_ids  # [T_r]
        self.log_probs    = log_probs     # [T_r]
        self.rewards      = rewards       # [T_r]
        self.values       = values        # [T_r]
        self.advantages   = None
        self.returns      = None

    def compute_gae(self, gamma: float = 1.0, lam: float = 0.95):
        """Generalised Advantage Estimation."""
        T   = len(self.rewards)
        adv = torch.zeros(T)
        gae = 0.0
        for t in reversed(range(T)):
            nv    = self.values[t+1].item() if t < T-1 else 0.0
            delta = self.rewards[t].item() + gamma * nv - self.values[t].item()
            gae   = delta + gamma * lam * gae
            adv[t] = gae
        self.advantages = adv
        self.returns    = adv + self.values


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE KL CONTROLLER
# ─────────────────────────────────────────────────────────────────────────────
class KLController:
    """
    Adaptively adjusts the KL coefficient β:
      if KL > target  → increase β  (more regularisation)
      if KL < target  → decrease β  (allow more exploration)
    """
    def __init__(self, init: float, target: float, horizon: int = 5000):
        self.value   = init
        self.target  = target
        self.horizon = horizon

    def update(self, kl: float, n: int):
        err        = (kl / (self.target + 1e-8)) - 1.0
        err        = max(-0.2, min(0.2, err))
        self.value = self.value * (1.0 + err * n / self.horizon)
        self.value = max(1e-4, min(1.0, self.value))
        return self.value


# ─────────────────────────────────────────────────────────────────────────────
# PPO TRAINER
# ─────────────────────────────────────────────────────────────────────────────
class PPOTrainer:
    """
    Full RLHF/PPO training loop.

    Usage:
        trainer = PPOTrainer(policy, ref, reward_model, tokenizer, cfg)
        trainer.train(prompts, total_episodes=1000)
    """

    def __init__(self, policy: LanguageModel, ref_model: LanguageModel,
                 reward_model: RewardModel, tokenizer: BPETokenizer,
                 cfg: RLHFConfig, device: str = "cpu"):

        self.policy  = policy.to(device)
        self.ref     = ref_model.to(device)
        self.rm      = reward_model.to(device)
        self.tok     = tokenizer
        self.cfg     = cfg
        self.device  = device

        # Freeze ref and reward model
        for p in self.ref.parameters(): p.requires_grad_(False)
        for p in self.rm.parameters():  p.requires_grad_(False)

        # Critic (value model) — separate copy of policy backbone
        self.critic = ValueModel(copy.deepcopy(policy)).to(device)

        # Optimisers
        self.pol_opt = AdamW(self.policy.parameters(), lr=cfg.learning_rate, eps=1e-8)
        self.val_opt = AdamW(self.critic.parameters(), lr=cfg.learning_rate * 2, eps=1e-8)

        # KL controller
        self.kl_ctrl = KLController(cfg.init_kl_coef, cfg.target_kl)

        # Running stats
        self.episode = 0
        self.history: List[Dict] = []

    # ── Rollout: generate a response ─────────────────────────────────────────
    @torch.no_grad()
    def _rollout(self, prompt_ids: torch.Tensor,
                 max_new: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample a response from the policy.
        Returns (response_ids [T_r], log_probs [T_r]).
        """
        self.policy.eval()
        input_ids = prompt_ids.unsqueeze(0)   # [1, T_p]
        resp_ids, log_probs = [], []

        for _ in range(max_new):
            out    = self.policy(input_ids)
            logits = out["logits"][0, -1]          # [V]
            probs  = F.softmax(logits / 0.9, -1)
            tok_id = torch.multinomial(probs.clamp(min=0).div(probs.clamp(min=0).sum()), 1)
            lp     = F.log_softmax(logits, -1)[tok_id]
            resp_ids.append(tok_id)
            log_probs.append(lp)
            input_ids = torch.cat([input_ids, tok_id.view(1,1)], dim=1)
            if tok_id.item() == self.tok.eos_token_id:
                break

        resp_tensor  = torch.cat(resp_ids).to(self.device)
        lp_tensor    = torch.cat(log_probs).to(self.device)
        self.policy.train()
        return resp_tensor, lp_tensor

    # ── Compute rewards with KL penalty ──────────────────────────────────────
    @torch.no_grad()
    def _compute_rewards(self, prompt_ids: torch.Tensor,
                         response_ids: torch.Tensor,
                         policy_lp: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        reward[t] = -β * KL(policy || ref)
        reward[-1] += reward_model_score   (terminal bonus)
        """
        full_ids = torch.cat([prompt_ids, response_ids]).unsqueeze(0)
        T_p, T_r = len(prompt_ids), len(response_ids)

        # Reward model score (scalar)
        rm_score = self.rm(full_ids).squeeze().clamp(-self.cfg.reward_clip, self.cfg.reward_clip)

        # Reference log-probs for response tokens
        ref_out    = self.ref(full_ids)
        ref_logits = ref_out["logits"][0, T_p-1 : T_p-1+T_r]   # [T_r, V]
        ref_lp     = F.log_softmax(ref_logits, -1)

        # Policy log-probs (recompute for gradient-free KL)
        pol_out    = self.policy(full_ids)
        pol_logits = pol_out["logits"][0, T_p-1 : T_p-1+T_r]
        pol_lp     = F.log_softmax(pol_logits, -1)

        T   = min(T_r, ref_lp.size(0), pol_lp.size(0))
        tok = response_ids[:T]

        # Per-token KL: π_pol(a|s) * log(π_pol/π_ref)
        kl = (pol_lp[:T].gather(1, tok.view(-1,1)).squeeze() -
              ref_lp[:T].gather(1, tok.view(-1,1)).squeeze())
        kl = kl.clamp(-5.0, 5.0)

        rewards        = -self.kl_ctrl.value * kl
        rewards        = rewards.clone()
        rewards[-1]    = rewards[-1] + rm_score.item()

        info = {"rm_score": rm_score.item(),
                "kl_mean":  kl.mean().item(),
                "kl_coef":  self.kl_ctrl.value}
        return rewards, info

    # ── Compute values ────────────────────────────────────────────────────────
    @torch.no_grad()
    def _compute_values(self, prompt_ids: torch.Tensor,
                        response_ids: torch.Tensor) -> torch.Tensor:
        full_ids = torch.cat([prompt_ids, response_ids]).unsqueeze(0)
        T_p = len(prompt_ids)
        T_r = len(response_ids)
        vals = self.critic(full_ids)                       # [1, T_full]
        return vals[0, T_p-1 : T_p-1+T_r].detach()       # [T_r]

    # ── PPO policy + value update ─────────────────────────────────────────────
    def _ppo_update(self, exps: List[Experience]) -> Dict:
        self.policy.train(); self.critic.train()
        pg_loss_total = val_loss_total = ent_total = 0.0
        updates = 0

        for _ in range(self.cfg.ppo_epochs):
            for exp in exps:
                p_ids = exp.prompt_ids.to(self.device)
                r_ids = exp.response_ids.to(self.device)
                old_lp = exp.log_probs.to(self.device)
                adv    = exp.advantages.to(self.device)
                ret    = exp.returns.to(self.device)

                full_ids = torch.cat([p_ids, r_ids]).unsqueeze(0)
                T_p, T_r = len(p_ids), len(r_ids)

                # ── Policy loss ──
                pol_out    = self.policy(full_ids)
                pol_logits = pol_out["logits"][0, T_p-1 : T_p-1+T_r]
                pol_lp_all = F.log_softmax(pol_logits, -1)
                T          = min(T_r, pol_lp_all.size(0), old_lp.size(0))
                tok        = r_ids[:T]
                new_lp     = pol_lp_all[:T].gather(1, tok.view(-1,1)).squeeze()

                ratio = (new_lp - old_lp[:T]).exp().clamp(0.0, 10.0)
                clip  = self.cfg.ppo_clip
                pg1   = -adv[:T] * ratio
                pg2   = -adv[:T] * ratio.clamp(1-clip, 1+clip)
                pg    = torch.max(pg1, pg2).mean()

                # Entropy bonus
                probs  = pol_lp_all[:T].exp()
                ent    = -(probs * pol_lp_all[:T]).sum(-1).mean()

                # ── Value loss ──
                vals   = self.critic(full_ids)[0, T_p-1 : T_p-1+T_r]
                vl     = F.mse_loss(vals[:T], ret[:T].detach())

                loss   = pg + self.cfg.value_loss_coef * vl - self.cfg.entropy_coef * ent

                self.pol_opt.zero_grad(); self.val_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.pol_opt.step(); self.val_opt.step()

                pg_loss_total += pg.item()
                val_loss_total += vl.item()
                ent_total      += ent.item()
                updates        += 1

        n = max(1, updates)
        return {"pg_loss": pg_loss_total/n, "val_loss": val_loss_total/n, "entropy": ent_total/n}

    # ── Main training loop ────────────────────────────────────────────────────
    def train(self, prompts: List[str], total_episodes: Optional[int] = None,
              max_new_tokens: int = 128, log_every: int = 10,
              save_dir: Optional[str] = None):
        """
        Full RLHF training loop.

        Args:
            prompts:        List of training prompts
            total_episodes: How many rollouts to run
            max_new_tokens: Max tokens per response
            log_every:      Print stats every N episodes
            save_dir:       If set, saves policy here when done
        """
        if total_episodes is None:
            total_episodes = self.cfg.total_episodes

        log.info(f"[RLHF] Starting PPO | episodes={total_episodes} | device={self.device}")
        log.info(f"[RLHF] KL target={self.cfg.target_kl} | clip={self.cfg.ppo_clip} | epochs={self.cfg.ppo_epochs}")

        for ep in range(1, total_episodes + 1):
            self.episode = ep

            # ── Sample prompt ──
            prompt = random.choice(prompts)
            msgs   = [
                {"role": "system",    "content": "You are a helpful, accurate, and friendly AI assistant."},
                {"role": "user",      "content": prompt},
            ]
            prompt_text = self.tok.apply_chat_template(msgs)
            prompt_ids  = torch.tensor(
                self.tok.encode(prompt_text, add_bos=True),
                dtype=torch.long, device=self.device
            )

            # ── Rollout ──
            resp_ids, log_probs = self._rollout(prompt_ids, max_new=max_new_tokens)
            if len(resp_ids) == 0:
                continue

            # ── Score ──
            rewards, reward_info = self._compute_rewards(prompt_ids, resp_ids, log_probs)

            # ── Values ──
            values = self._compute_values(prompt_ids, resp_ids)
            T      = min(len(resp_ids), len(rewards), len(values), len(log_probs))
            if T == 0:
                continue

            # ── Build experience ──
            exp = Experience(prompt_ids, resp_ids[:T], log_probs[:T], rewards[:T], values[:T])
            exp.compute_gae(self.cfg.gamma, self.cfg.gae_lambda)

            # ── PPO update ──
            update_info = self._ppo_update([exp])

            # ── Update KL controller ──
            self.kl_ctrl.update(reward_info["kl_mean"], ep)

            # ── Stats ──
            stats = {**reward_info, **update_info, "episode": ep}
            self.history.append(stats)

            if ep % log_every == 0:
                resp_text = self.tok.decode(resp_ids[:T].tolist())
                log.info(f"\n{'─'*60}")
                log.info(f"  Episode   : {ep}/{total_episodes}")
                log.info(f"  Prompt    : {prompt[:70]}...")
                log.info(f"  Response  : {resp_text[:80]}...")
                log.info(f"  RM Score  : {reward_info['rm_score']:+.4f}")
                log.info(f"  KL mean   : {reward_info['kl_mean']:.4f}  coef={reward_info['kl_coef']:.4f}")
                log.info(f"  PG loss   : {update_info['pg_loss']:.4f}")
                log.info(f"  Value loss: {update_info['val_loss']:.4f}")
                log.info(f"  Entropy   : {update_info['entropy']:.4f}")

        log.info("\n[RLHF] Training complete!")

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            self.policy.save_pretrained(save_dir)
            log.info(f"[RLHF] Policy saved → {save_dir}")

        return self.policy

    def get_stats_summary(self) -> Dict:
        """Return averaged stats over all episodes."""
        if not self.history: return {}
        keys = self.history[0].keys()
        return {k: sum(h[k] for h in self.history) / len(self.history)
                for k in keys if isinstance(self.history[0][k], float)}


# ─────────────────────────────────────────────────────────────────────────────
# QUICK DEMO
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from config import MODEL_SIZES, RLHFConfig
    from dataset import SAMPLE_PRETRAIN_DATA

    print("[RLHF Demo] Building nano model...")
    cfg    = MODEL_SIZES["nano"]
    policy = LanguageModel(cfg)
    ref    = copy.deepcopy(policy)
    rm_bb  = LanguageModel(cfg)
    rm     = RewardModel(rm_bb)

    tok = BPETokenizer()
    tok.train(SAMPLE_PRETRAIN_DATA * 5, vocab_size=1000, min_frequency=1, verbose=False)

    rlhf_cfg = RLHFConfig(ppo_epochs=1, total_episodes=5, init_kl_coef=0.1)
    trainer  = PPOTrainer(policy, ref, rm, tok, rlhf_cfg, device="cpu")
    trainer.train(["What is AI?", "Explain Python.", "How do neural networks work?"],
                  total_episodes=5, max_new_tokens=20, log_every=1)
    print("\nRLHF demo PASSED ✓")
