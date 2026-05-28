# MyAI — Production-Grade LLM Built From Scratch
### Works on Windows, Mac, Linux | CPU or GPU

---

## What This Is

A **complete AI system** you own and run yourself — same architecture as LLaMA 3 / Mistral:

| Component | What it does |
|-----------|-------------|
| `model.py` | Transformer: RMSNorm + RoPE + GQA + SwiGLU + KV-Cache |
| `tokenizer.py` | BPE tokenizer (same as GPT-4) trained on your data |
| `dataset.py` | Pre-training, SFT, and RLHF preference datasets |
| `trainer.py` | Pre-training → SFT → Reward model training |
| `inference.py` | Streaming generation, beam search, sampling |
| `rlhf/ppo_trainer.py` | PPO/RLHF — same technique as ChatGPT alignment |
| `server/app.py` | FastAPI REST server with streaming SSE |
| `web/index.html` | ChatGPT-style browser chat UI |
| `cli.py` | Rich terminal chat interface |
| `scripts/pipeline.py` | One-command full training pipeline |

---

## STEP 0 — Install Requirements

### Windows (open Command Prompt or PowerShell)

```bat
REM 1. Install Python 3.10+ from https://python.org  (tick "Add to PATH")

REM 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

REM 3. Install PyTorch — CHOOSE ONE:

REM    CPU only (works on any PC):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

REM    NVIDIA GPU (CUDA 12.1):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

REM 4. Install everything else:
pip install fastapi "uvicorn[standard]" pydantic tqdm numpy rich regex sentencepiece

REM OR use the automated setup:
setup.bat
```

---

## STEP 1 — Train the Tokenizer

```bat
venv\Scripts\activate
python scripts\pipeline.py --step tokenizer --vocab-size 8000
```

**Output:**
```
[Tokenizer] Building initial vocabulary from 1 documents...
[Tokenizer] Training BPE merges: 100%|████████| 7927/7927
[Tokenizer] Done. Vocab size: 8,000
[Tokenizer] Saved → tokenizer/  (vocab=8,000)
```

---

## STEP 2 — Pre-Train

```bat
python scripts\pipeline.py --step pretrain --model nano --steps 500
```

**What happens:** Model learns to predict the next token from raw text.
Loss goes from ~9.0 → ~3.0 as it learns patterns.

```
[step      10]  train_loss=8.92340  lr=0.00006  grad_norm=2.31
[step     100]  train_loss=5.43210  lr=0.00028  grad_norm=1.12
[step     500]  val_loss=3.21000   val_ppl=24.76
[Checkpoint] ★ New best saved → checkpoints/pretrain/best
```

---

## STEP 3 — Fine-Tune (SFT)

```bat
python scripts\pipeline.py --step sft --model nano --steps 200
```

**What happens:** Model learns to follow instructions — turns text predictor into assistant.

```
[step      10]  sft_loss=2.43120  lr=0.00009
[step     100]  sft_val_loss=1.87430
[Checkpoint] ★ New best saved → checkpoints/sft/best
```

---

## STEP 4 — Train Reward Model

```bat
python scripts\pipeline.py --step reward --model nano --steps 100
```

**What happens:** Learns which responses humans prefer.

```
[step      10]  reward_loss=0.6931  accuracy=0.50   ← random at start
[step      50]  reward_loss=0.4123  accuracy=0.73
[step     100]  reward_loss=0.2341  accuracy=0.88   ← learning preferences
```

---

## STEP 5 — RLHF with PPO

```bat
python scripts\pipeline.py --step rlhf --rlhf-episodes 100
```

**What happens:** Policy optimised to maximise reward while staying close to SFT model.

```
[Episode 10/100]
  Prompt:    What is machine learning?
  Response:  Machine learning is a field of AI...
  RM Score:  +0.8234
  KL div:    0.0421   coef=0.2000
  PG loss:   0.0234
  Value loss: 0.1234
```

---

## STEP 6 — Start the Server

```bat
python scripts\pipeline.py --step serve
```

Then open **http://localhost:8000** in your browser.

---

## STEP 7 — Console Chat

```bat
python cli.py
```

**Commands inside chat:**
```
/help          Show all commands
/settings      View current generation settings
/set temp 0.9  Change temperature to 0.9
/set stream on Turn streaming on
/info          Show model info
/benchmark     Speed test
/save          Save conversation to JSON
/clear         Clear conversation
/quit          Exit
```

**One-shot mode:**
```bat
python cli.py --prompt "Explain quantum computing"
python cli.py --no-stream --prompt "Write a sort function"
```

---

## STEP 8 — Use the REST API

```bat
REM Chat (non-streaming)
curl -X POST http://localhost:8000/chat ^
  -H "Content-Type: application/json" ^
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}"

REM Streaming
curl -X POST http://localhost:8000/chat/stream ^
  -H "Content-Type: application/json" ^
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Tell me about AI\"}],\"stream\":true}"

REM Health check
curl http://localhost:8000/health

REM Model info  
curl http://localhost:8000/model/info
```

**Response:**
```json
{
  "session_id": "uuid-here",
  "message": {"role": "assistant", "content": "Hello! How can I help?"},
  "usage": {"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14},
  "latency_ms": 142.5,
  "model": "MyAI"
}
```

---

## Full Pipeline (One Command)

```bat
python scripts\pipeline.py --all --model nano
```

This runs ALL steps automatically: tokenizer → pretrain → sft → reward → rlhf

---

## Model Sizes

| Size | ~Params | RAM | When to use |
|------|---------|-----|-------------|
| nano | 7M | 1 GB | Testing, learning |
| micro | 30M | 2 GB | Quick experiments |
| small | 125M | 4 GB | First real model |
| medium | 350M | 8 GB | Better quality |
| large | 1.3B | 16 GB | Production (GPU) |
| xl | 2.5B | 32 GB | High quality (GPU) |
| xxl | 7B | 80 GB | State of the art |

---

## Training Data

Drop your own `.txt` or `.jsonl` files in `data/` before training.

**Pre-training** (any text files):
```
data/wikipedia.txt
data/books.txt
data/code.txt
```

**SFT** (`data/sft.jsonl` — one JSON per line):
```json
{"messages": [{"role": "user", "content": "What is Python?"}, {"role": "assistant", "content": "Python is..."}]}
```

**RLHF** (`data/preferences.jsonl`):
```json
{"prompt": "How do I learn coding?", "chosen": "Great answer...", "rejected": "Bad answer..."}
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `python not found` | Add Python to PATH during install |
| `No module named torch` | Run `pip install torch ...` inside venv |
| `CUDA out of memory` | Add `--batch 1` or use `--model nano` |
| Loss is NaN | Lower `--lr 1e-4`, check data has valid text |
| Slow on CPU | Normal — use `--model nano` for CPU |
| Port 8000 in use | Add `--port 8001` to serve command |

---

## Windows Quick-Start Cheatsheet

```bat
REM === SETUP (one time) ===
python -m venv venv
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install fastapi "uvicorn[standard]" pydantic tqdm numpy rich regex sentencepiece

REM === TRAIN (run in order) ===
python scripts\pipeline.py --step tokenizer
python scripts\pipeline.py --step pretrain --model nano --steps 500
python scripts\pipeline.py --step sft      --model nano --steps 200

REM === RUN ===
python scripts\pipeline.py --step serve     ← web browser UI
python cli.py                               ← terminal chat
```

That's it. You now own a complete AI system.
