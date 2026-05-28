"""
================================================================================
 MyAI — scripts/pipeline.py
 End-to-end training pipeline runner.
 Windows-safe, all steps can be run individually.

 Usage:
   python scripts/pipeline.py --step tokenizer
   python scripts/pipeline.py --step pretrain  --model nano --steps 500
   python scripts/pipeline.py --step sft       --model nano --steps 200
   python scripts/pipeline.py --step reward    --model nano --steps 100
   python scripts/pipeline.py --step rlhf      --episodes 50
   python scripts/pipeline.py --step serve     --port 8000
   python scripts/pipeline.py --all            --model nano  (full pipeline)
================================================================================
"""
from __future__ import annotations
import sys, os, argparse, json, textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


# ─────────────────────────────────────────────────────────────────────────────
def banner(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
def step_tokenizer(vocab_size=8000, data_dir="data", out_dir="tokenizer"):
    banner("STEP 1 — Train Tokenizer")
    from tokenizer import BPETokenizer
    from dataset import create_sample_data, SAMPLE_PRETRAIN_DATA
    import json as _json

    create_sample_data(data_dir)
    texts = []
    dp    = Path(data_dir)
    for fp in dp.rglob("*.txt"):
        texts.append(fp.read_text(encoding="utf-8", errors="replace"))
    for fp in dp.rglob("*.jsonl"):
        with open(fp, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    obj = _json.loads(line.strip())
                    for key in ("text","content"):
                        if key in obj: texts.append(obj[key]); break
                    if "messages" in obj:
                        for m in obj["messages"]: texts.append(m.get("content",""))
                except: pass

    if not texts:
        print("  [!] No data files found — using built-in sample data.")
        texts = SAMPLE_PRETRAIN_DATA * 20

    print(f"  Training BPE tokenizer on {len(texts):,} documents...")
    tok = BPETokenizer()
    tok.train(texts, vocab_size=vocab_size, min_frequency=1, verbose=True)
    tok.save(out_dir)
    print(f"\n  [OK] Tokenizer saved to {out_dir}/  (vocab={tok.vocab_size:,})")
    return tok


# ─────────────────────────────────────────────────────────────────────────────
def step_pretrain(model_size="nano", data_dir="data", output_dir="checkpoints/pretrain",
                  total_steps=500, batch_size=2, lr=3e-4, seq_len=128, device="auto"):
    banner(f"STEP 2 — Pre-Training  [{model_size} model, {total_steps} steps]")
    from trainer import run_training
    run_training(model_size=model_size, mode="pretrain", data_dir=data_dir,
                 output_dir=output_dir, total_steps=total_steps,
                 batch_size=batch_size, learning_rate=lr, seq_len=seq_len,resume_from=None,device=device)
                 #warmup_steps=max(10, total_steps // 10), device=device)
    print(f"\n  [OK] Pre-training done! Checkpoints: {output_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
def step_sft(model_size="nano", data_dir="data", output_dir="checkpoints/sft",
             total_steps=200, batch_size=2, lr=1e-4, seq_len=256, device="auto"):
    banner(f"STEP 3 — Supervised Fine-Tuning  [{model_size}, {total_steps} steps]")
    from trainer import run_training
    run_training(model_size=model_size, mode="sft", data_dir=data_dir,
                 output_dir=output_dir, total_steps=total_steps,
                 batch_size=batch_size, learning_rate=lr, seq_len=seq_len,
                 resume_from=None,device=device)
                 #warmup_steps=max(10, total_steps // 10), device=device)
    print(f"\n  [OK] SFT done! Checkpoints: {output_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
def step_reward(model_size="nano", data_dir="data", output_dir="checkpoints/reward",
                total_steps=100, batch_size=2, device="auto"):
    banner(f"STEP 4 — Reward Model Training")
    from trainer import run_training
    run_training(model_size=model_size, mode="reward", data_dir=data_dir,
                 output_dir=output_dir, total_steps=total_steps,
                 batch_size=batch_size, learning_rate=1e-4, seq_len=256,
                 warmup_steps=10, device=device)
    print(f"\n  [OK] Reward model done! Checkpoints: {output_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
def step_rlhf(policy_path="checkpoints/sft/best", reward_path="checkpoints/reward/best",
              output_dir="checkpoints/rlhf", episodes=50, device="auto"):
    banner(f"STEP 5 — RLHF / PPO Training  [{episodes} episodes]")
    import copy, torch
    from model import LanguageModel, RewardModel
    from tokenizer import BPETokenizer
    from config import MODEL_SIZES, RLHFConfig
    from rlhf.ppo_trainer import PPOTrainer
    from dataset import SAMPLE_PRETRAIN_DATA

    if Path(policy_path).exists() and (Path(policy_path)/"config.json").exists():
        policy = LanguageModel.from_pretrained(policy_path, device="cpu")
        print(f"  Loaded policy from {policy_path}")
    else:
        print(f"  [!] Policy not found at {policy_path}. Using fresh nano model.")
        policy = LanguageModel(MODEL_SIZES["nano"])

    ref   = copy.deepcopy(policy)
    rm_bb = copy.deepcopy(policy)
    rm    = RewardModel(rm_bb)

    if Path(reward_path).exists() and (Path(reward_path)/"model.pt").exists():
        try:
            sd = torch.load(Path(reward_path)/"model.pt", weights_only=True, map_location="cpu")
            rm.load_state_dict(sd)
            print(f"  Loaded reward model from {reward_path}")
        except Exception as e:
            print(f"  [!] Could not load reward model ({e}) — using random weights.")

    tok_path = "tokenizer"
    if Path(tok_path).exists() and (Path(tok_path)/"vocab.json").exists():
        tok = BPETokenizer.load(tok_path)
    else:
        tok = BPETokenizer()
        tok.train(SAMPLE_PRETRAIN_DATA * 5, vocab_size=2000, min_frequency=1, verbose=False)

    rlhf_cfg = RLHFConfig(total_episodes=episodes, ppo_epochs=2)
    trainer  = PPOTrainer(policy, ref, rm, tok, rlhf_cfg, device=device)

    prompts = [
        "What is machine learning?",
        "Explain neural networks in simple terms.",
        "Write a Python function to sort a list.",
        "What is the difference between AI and ML?",
        "How do transformers work?",
        "What is gradient descent?",
        "Explain backpropagation.",
        "What makes a good AI model?",
    ]

    trainer.train(prompts, total_episodes=episodes, max_new_tokens=64,
                  log_every=max(1, episodes // 5), save_dir=output_dir)
    print(f"\n  [OK] RLHF done! Policy saved to {output_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
def step_serve(model_path="checkpoints/sft/final", host="0.0.0.0", port=8000):
    banner(f"STEP 6 — Web Server  [http://localhost:{port}]")
    import uvicorn
    from config import ServerConfig
    import server.app as app_module
    app_module._config = ServerConfig(host=host, port=port, model_path=model_path)
    print(f"  Chat UI  : http://localhost:{port}")
    print(f"  API Docs : http://localhost:{port}/docs")
    print(f"  Health   : http://localhost:{port}/health")
    print(f"\n  Press Ctrl+C to stop.\n")
    uvicorn.run("server.app:app", host=host, port=port, reload=False, log_level="info")


# ─────────────────────────────────────────────────────────────────────────────
def run_all(args):
    banner("FULL TRAINING PIPELINE")
    print("  Steps: Tokenizer → Pretrain → SFT → Reward → RLHF → Serve\n")
    step_tokenizer(args.vocab_size, args.data)
    step_pretrain(args.model, args.data, total_steps=args.pretrain_steps,
                  batch_size=args.batch, device=args.device, seq_len=args.seq_len)
    step_sft(args.model, args.data, total_steps=args.sft_steps,
             batch_size=args.batch, device=args.device, seq_len=args.seq_len)
    step_reward(args.model, args.data, total_steps=args.reward_steps,
                batch_size=args.batch, device=args.device)
    step_rlhf(episodes=args.rlhf_episodes, device=args.device)
    banner("PIPELINE COMPLETE!")
    print(f"  Your model is at: checkpoints/rlhf/")
    print(f"  Start server:     python scripts/pipeline.py --step serve")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="MyAI — Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
          Quick start (Windows):
            python scripts/pipeline.py --step tokenizer
            python scripts/pipeline.py --step pretrain  --model nano --steps 500
            python scripts/pipeline.py --step sft       --model nano --steps 200
            python scripts/pipeline.py --step serve

          Full pipeline (one command):
            python scripts/pipeline.py --all --model nano

          Use a GPU (if available):
            python scripts/pipeline.py --step pretrain --model small --device cuda
        """)
    )
    ap.add_argument("--all",             action="store_true")
    ap.add_argument("--step",            default=None,
                    choices=["tokenizer","pretrain","sft","reward","rlhf","serve"])
    ap.add_argument("--model",   "-m",   default="nano",
                    choices=["nano","micro","small","medium","large","xl","xxl"])
    ap.add_argument("--data",            default="data")
    ap.add_argument("--device",  "-d",   default="auto")
    ap.add_argument("--batch",           default=2,      type=int)
    ap.add_argument("--seq-len",         default=128,    type=int)
    ap.add_argument("--vocab-size",      default=8000,   type=int)
    ap.add_argument("--steps",           default=500,    type=int,
                    help="Steps for the chosen training step")
    ap.add_argument("--pretrain-steps",  default=500,    type=int)
    ap.add_argument("--sft-steps",       default=200,    type=int)
    ap.add_argument("--reward-steps",    default=100,    type=int)
    ap.add_argument("--rlhf-episodes",   default=50,     type=int)
    ap.add_argument("--host",            default="0.0.0.0")
    ap.add_argument("--port",            default=8000,   type=int)
    ap.add_argument("--model-path",      default="checkpoints/sft/final")
    ap.add_argument("--lr",              default=3e-4,   type=float)
    a = ap.parse_args()

    if a.all:
        run_all(a)
    elif a.step == "tokenizer":
        step_tokenizer(a.vocab_size, a.data)
    elif a.step == "pretrain":
        step_pretrain(a.model, a.data, total_steps=a.steps or a.pretrain_steps,
                      batch_size=a.batch, lr=a.lr, seq_len=a.seq_len, device=a.device)
    elif a.step == "sft":
        step_sft(a.model, a.data, total_steps=a.steps or a.sft_steps,
                 batch_size=a.batch, lr=a.lr, seq_len=a.seq_len, device=a.device)
    elif a.step == "reward":
        step_reward(a.model, a.data, total_steps=a.steps or a.reward_steps,
                    batch_size=a.batch, device=a.device)
    elif a.step == "rlhf":
        step_rlhf(episodes=a.rlhf_episodes, device=a.device)
    elif a.step == "serve":
        step_serve(model_path=a.model_path, host=a.host, port=a.port)
    else:
        ap.print_help()
