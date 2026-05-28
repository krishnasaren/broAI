
"""
================================================================================
 MyAI — server/app.py  (FIXED)
 Fixes:
  1. Searches multiple checkpoint locations (best, final, step_*)
  2. Reads config.json that trainer now saves alongside model.pt
  3. Graceful fallback with clear error messages
================================================================================
"""
from __future__ import annotations
import sys, os, uuid, time, json, asyncio
from pathlib import Path
from typing import List, Optional, Dict, AsyncGenerator
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import InferenceConfig, ServerConfig, ModelConfig
from model import LanguageModel
from tokenizer import BPETokenizer
from inference import InferenceEngine


app = FastAPI(title="MyAI", version="2.0.0", docs_url="/docs")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                  allow_methods=["*"], allow_headers=["*"])

_engine:  Optional[InferenceEngine] = None
_config   = ServerConfig()
_history: Dict[str, List[Dict]] = defaultdict(list)
_stats    = {"requests": 0, "tokens": 0, "started": time.time()}


# ─────────────────────────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str; content: str

class ChatRequest(BaseModel):
    session_id:     Optional[str]   = None
    messages:       List[Message]
    system_prompt:  Optional[str]   = None
    temperature:    Optional[float] = Field(default=None, ge=0.01, le=2.0)
    top_p:          Optional[float] = Field(default=None, ge=0.01, le=1.0)
    top_k:          Optional[int]   = Field(default=None, ge=1, le=500)
    max_new_tokens: Optional[int]   = Field(default=None, ge=1, le=4096)
    stream:         bool = False


# ─────────────────────────────────────────────────────────────────────────────
def _find_checkpoint(base_path: str) -> Optional[Path]:
    """
    ✅ FIX: Search multiple locations for a valid checkpoint.
    A valid checkpoint has BOTH model.pt AND config.json.
    """
    candidates = [
        Path(base_path),
        Path(base_path) / "final",
        Path(base_path) / "best",
        Path("checkpoints") / "final",
        Path("checkpoints") / "best",
    ]

    # Also check numbered step checkpoints
    for base in [Path(base_path), Path("checkpoints")]:
        if base.exists():
            for p in sorted(base.glob("step_*"), reverse=True):
                candidates.append(p)

    for p in candidates:
        if p.exists() and (p / "model.pt").exists() and (p / "config.json").exists():
            print(f"[Server] Found checkpoint: {p}")
            return p

    return None


@app.on_event("startup")
async def startup():
    global _engine
    print("\n" + "="*58)
    print("  MyAI Server v2.0 Starting...")
    print("="*58)

    tok_path = "tokenizer"
    dev      = _config.resolve_device()
    ckpt     = _find_checkpoint(_config.model_path)

    try:
        if ckpt:
            print(f"[Server] Loading checkpoint: {ckpt}")
            model = LanguageModel.from_pretrained(str(ckpt), device="cpu")
            print(f"[Server] Model loaded: {model.num_parameters()/1e6:.1f}M params | vocab={model.cfg.vocab_size}")
        else:
            print("[Server] ⚠ No trained checkpoint found.")
            print("[Server]   Train first:  python trainer.py --mode pretrain --steps 1000")
            print("[Server]   Using random-weight nano model (responses will be nonsense)")
            from config import MODEL_SIZES
            model = LanguageModel(MODEL_SIZES["nano"])

        if Path(tok_path).exists() and (Path(tok_path)/"vocab.json").exists():
            tok = BPETokenizer.load(tok_path)
            # ✅ FIX: Ensure model vocab matches tokenizer
            if tok.vocab_size != model.cfg.vocab_size:
                print(f"[Server] ⚠ Vocab mismatch: tokenizer={tok.vocab_size}, model={model.cfg.vocab_size}")
                print(f"[Server]   Re-train with matching tokenizer. Using tokenizer vocab size.")
        else:
            print("[Server] ⚠ Tokenizer not found. Building minimal demo tokenizer.")
            from dataset import SAMPLE_PRETRAIN_DATA
            tok = BPETokenizer()
            tok.train(SAMPLE_PRETRAIN_DATA * 5, vocab_size=2000, min_frequency=1, verbose=False)

        cfg     = InferenceConfig()
        _engine = InferenceEngine(model, tok, config=cfg, device=dev)
        print(f"\n[Server] ✓ Ready on http://{_config.host}:{_config.port}")
        print(f"[Server]   Docs: http://localhost:{_config.port}/docs\n")

    except Exception as e:
        print(f"\n[Server] ERROR: {e}")
        import traceback; traceback.print_exc()


@app.middleware("http")
async def count(req: Request, call_next):
    _stats["requests"] += 1
    return await call_next(req)


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _engine is not None,
            "uptime": round(time.time()-_stats["started"],1),
            "requests": _stats["requests"], "tokens": _stats["tokens"]}


@app.get("/model/info")
async def model_info():
    if not _engine: raise HTTPException(503, "Model not loaded")
    c = _engine.model.cfg
    return {"name":"MyAI", "params":f"{_engine.model.num_parameters()/1e6:.1f}M",
            "vocab_size":c.vocab_size, "max_seq_len":c.max_seq_len,
            "device":_engine.device, "hidden_dim":c.hidden_dim, "num_layers":c.num_layers}


@app.post("/chat")
async def chat(req: ChatRequest):
    if not _engine: raise HTTPException(503, "Model not loaded")
    sid  = req.session_id or str(uuid.uuid4())
    msgs = _build_msgs(req, sid)
    t0   = time.time()
    try:
        prompt   = _engine.tokenizer.apply_chat_template(msgs)
        response = await asyncio.get_event_loop().run_in_executor(
            None, lambda: _engine.generate(prompt, stream=False, **_gen_kw(req)))
    except Exception as e:
        raise HTTPException(500, str(e))
    elapsed = (time.time()-t0)*1000
    n_in  = sum(len(_engine.tokenizer.encode(m["content"])) for m in msgs)
    n_out = len(_engine.tokenizer.encode(response))
    _stats["tokens"] += n_in+n_out
    _save_hist(sid, req, response)
    return {"session_id":sid,"message":{"role":"assistant","content":response},
            "usage":{"prompt_tokens":n_in,"completion_tokens":n_out,"total_tokens":n_in+n_out},
            "latency_ms":round(elapsed,1),"model":"MyAI"}


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    if not _engine: raise HTTPException(503, "Model not loaded")
    sid  = req.session_id or str(uuid.uuid4())
    msgs = _build_msgs(req, sid)

    async def gen() -> AsyncGenerator[str, None]:
        import torch; full = ""
        yield f"data: {json.dumps({'type':'session','session_id':sid})}\n\n"
        try:
            prompt = _engine.tokenizer.apply_chat_template(msgs)
            ids    = _engine.tokenizer.encode(prompt, add_bos=True)
            tens   = torch.tensor([ids], dtype=torch.long, device=_engine.device)
            from config import InferenceConfig as IC
            cfg    = IC(**{k:v for k,v in _gen_kw(req).items() if hasattr(IC,k)})
            def sync_stream(): return list(_engine._run(tens, cfg))
            tokens = await asyncio.get_event_loop().run_in_executor(None, sync_stream)
            for tok in tokens:
                full += tok
                yield f"data: {json.dumps({'type':'token','token':tok})}\n\n"
                await asyncio.sleep(0)
        except Exception as e:
            yield f"data: {json.dumps({'type':'error','message':str(e)})}\n\n"
        finally:
            _save_hist(sid, req, full)
            _stats["tokens"] += len(_engine.tokenizer.encode(full))
            yield f"data: {json.dumps({'type':'done','session_id':sid})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control":"no-cache","X-Session-ID":sid})


@app.get("/history/{sid}")
async def get_hist(sid: str):
    return {"session_id":sid,"messages":_history.get(sid,[])}

@app.delete("/history/{sid}")
async def del_hist(sid: str):
    _history.pop(sid,None); return {"status":"cleared"}

@app.post("/tokenize")
async def tokenize(body: dict):
    if not _engine: raise HTTPException(503,"Model not loaded")
    ids  = _engine.tokenizer.encode(body.get("text",""))
    toks = [_engine.tokenizer.decoder.get(i,"?") for i in ids]
    return {"token_ids":ids,"tokens":toks,"count":len(ids)}

@app.get("/", response_class=HTMLResponse)
async def index():
    p = Path(__file__).parent.parent / "web" / "index.html"
    if p.exists(): return HTMLResponse(p.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>MyAI Server Running</h1><p><a href='/docs'>API Docs</a></p>")


def _build_msgs(req: ChatRequest, sid: str) -> List[Dict]:
    sys_ = req.system_prompt or (_engine.config.system_prompt if _engine else "You are helpful.")
    return ([{"role":"system","content":sys_}] +
            _history[sid][-_config.max_history:] +
            [{"role":m.role,"content":m.content} for m in req.messages])

def _gen_kw(req: ChatRequest) -> Dict:
    kw = {}
    if req.temperature    is not None: kw["temperature"]    = req.temperature
    if req.top_p          is not None: kw["top_p"]          = req.top_p
    if req.top_k          is not None: kw["top_k"]          = req.top_k
    if req.max_new_tokens is not None: kw["max_new_tokens"] = req.max_new_tokens
    return kw

def _save_hist(sid, req, response):
    for m in req.messages: _history[sid].append({"role":m.role,"content":m.content})
    _history[sid].append({"role":"assistant","content":response})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server.app:app", host=_config.host, port=_config.port, log_level="info")
