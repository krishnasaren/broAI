"""
================================================================================
 MyAI — cli.py
 Rich interactive terminal chat interface. Works on Windows, Mac, Linux.
 No external dependencies beyond the project itself.

 Usage:
   python cli.py                               # Interactive chat
   python cli.py --prompt "What is AI?"        # One-shot
   python cli.py --checkpoint checkpoints/best # Load trained model
   python cli.py --model small                 # Choose model size
   python cli.py --list-sizes                  # Show all sizes
================================================================================
"""
from __future__ import annotations
import sys, os, time, json, argparse, textwrap, math
from pathlib import Path
from typing import List, Dict, Optional

# Windows: force UTF-8 output
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    os.system("chcp 65001 > nul 2>&1")   # Switch console to UTF-8

sys.path.insert(0, str(Path(__file__).parent))


# ─────────────────────────────────────────────────────────────────────────────
# ANSI COLOURS  (work on Windows 10+ with VT100 mode)
# ─────────────────────────────────────────────────────────────────────────────
def _enable_ansi_windows():
    """Enable ANSI escape codes on Windows 10+."""
    if sys.platform == "win32":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
        except Exception:
            pass

_enable_ansi_windows()

class C:
    R  = "\033[0m"      # reset
    B  = "\033[1m"      # bold
    D  = "\033[2m"      # dim
    UL = "\033[4m"      # underline
    # Foreground 256-colour
    PURPLE  = "\033[38;5;141m"
    BLUE    = "\033[38;5;75m"
    CYAN    = "\033[38;5;87m"
    GREEN   = "\033[38;5;114m"
    YELLOW  = "\033[38;5;221m"
    RED     = "\033[38;5;203m"
    WHITE   = "\033[97m"
    GRAY    = "\033[38;5;244m"
    ORANGE  = "\033[38;5;208m"

def c(text: str, *codes) -> str:
    return "".join(codes) + str(text) + C.R


# ─────────────────────────────────────────────────────────────────────────────
# BANNER
# ─────────────────────────────────────────────────────────────────────────────
BANNER = (
    "\n" + C.PURPLE + C.B +
    "\n    __  ___      ___    ____"
    "\n   /  |/  /_  __/   |  /  _/"
    "\n  / /|_/ / / / / /| |  / /"
    "\n / /  / / /_/ / ___ |_/ /"
    "\n/_/  /_/  ,__/ /_/  |_/___/"
    "\n       /____/\n" + C.R +
    C.GRAY + "  Production-Grade AI System -- Built From Scratch" + C.R + "\n" +
    C.PURPLE + "-"*52 + C.R
)


HELP = f"""
{c("COMMANDS", C.B, C.CYAN)}
  {c("/help",      C.YELLOW)}        Show this help
  {c("/clear",     C.YELLOW)}        Clear conversation
  {c("/history",   C.YELLOW)}        Show conversation history
  {c("/settings",  C.YELLOW)}        View/change generation settings
  {c("/set",       C.YELLOW)} k v    Set a setting  (e.g. /set temperature 0.9)
  {c("/info",      C.YELLOW)}        Show model information
  {c("/benchmark", C.YELLOW)}        Run generation speed test
  {c("/save",      C.YELLOW)} [file] Save conversation to JSON
  {c("/load",      C.YELLOW)} file   Load conversation from JSON
  {c("/system",    C.YELLOW)} text   Set system prompt
  {c("/stream",    C.YELLOW)}        Toggle streaming on/off
  {c("/quit",      C.YELLOW)}        Exit

{c("SHORTCUTS", C.B, C.CYAN)}
  {c("Enter",        C.YELLOW)}  Send message
  {c("Ctrl+C",       C.YELLOW)}  Stop generation / Exit
  {c("Up/Down",      C.YELLOW)}  Navigate input history  (if readline available)
"""


# ─────────────────────────────────────────────────────────────────────────────
# MARKDOWN → TERMINAL RENDERER
# ─────────────────────────────────────────────────────────────────────────────
class TerminalRenderer:
    """Renders a subset of Markdown to coloured terminal output."""

    @staticmethod
    def render(text: str, width: int = 76, indent: str = "  "):
        lines    = text.replace("\r\n", "\n").split("\n")
        in_code  = False
        code_buf: List[str] = []
        lang     = ""

        for raw in lines:
            stripped = raw.strip()

            # ── Code block ──────────────────────────────────────────────────
            if stripped.startswith("```"):
                if not in_code:
                    in_code  = True
                    lang     = stripped[3:].strip() or "code"
                    code_buf = []
                    border   = "─" * min(54, width)
                    print(f"\n{indent}{c(f'┌─ {lang} ', C.CYAN)}{c(border, C.GRAY)}")
                else:
                    for cl in code_buf:
                        print(f"{indent}{c('│', C.CYAN)} {c(cl, C.YELLOW)}")
                    border = "─" * min(54, width)
                    print(f"{indent}{c('└' + border, C.CYAN)}\n")
                    in_code  = False
                    code_buf = []
                continue

            if in_code:
                code_buf.append(raw)
                continue

            # ── Headings ─────────────────────────────────────────────────────
            if stripped.startswith("### "):
                print(f"\n{indent}{c(stripped[4:], C.B, C.CYAN)}")
            elif stripped.startswith("## "):
                print(f"\n{indent}{c(stripped[3:], C.B, C.PURPLE)}")
            elif stripped.startswith("# "):
                print(f"\n{indent}{c(stripped[2:], C.B, C.WHITE)}")

            # ── Horizontal rule ───────────────────────────────────────────────
            elif stripped in ("---", "===", "***"):
                print(f"\n{indent}{c('─'*62, C.GRAY)}\n")

            # ── Blockquote ────────────────────────────────────────────────────
            elif stripped.startswith("> "):
                body = TerminalRenderer._inline(stripped[2:])
                print(f"{indent}{c('  ▌', C.YELLOW)} {c(body, C.GRAY)}")

            # ── Bullet list ───────────────────────────────────────────────────
            elif stripped.startswith(("- ", "* ", "• ")):
                body = TerminalRenderer._inline(stripped[2:])
                print(f"{indent}  {c('•', C.PURPLE)} {body}")

            # ── Numbered list ─────────────────────────────────────────────────
            elif len(stripped) > 2 and stripped[0].isdigit() and stripped[1] in ".)" :
                num, _, rest = stripped.partition(stripped[1])
                print(f"{indent}  {c(num+stripped[1], C.BLUE)} {TerminalRenderer._inline(rest.strip())}")

            # ── Normal paragraph ──────────────────────────────────────────────
            elif stripped:
                rendered = TerminalRenderer._inline(stripped)
                wrapped  = textwrap.fill(rendered, width=width,
                                         initial_indent=indent,
                                         subsequent_indent=indent,
                                         break_long_words=False)
                print(wrapped)
            else:
                print()

        if in_code and code_buf:          # Unclosed code block
            for cl in code_buf:
                print(f"{indent}{c('│', C.CYAN)} {c(cl, C.YELLOW)}")
            print(f"{indent}{c('└' + '─'*54, C.CYAN)}")

    @staticmethod
    def _inline(text: str) -> str:
        """Process inline markdown: **bold**, *italic*, `code`."""
        import re
        # Bold + italic
        text = re.sub(r'\*\*\*(.+?)\*\*\*', lambda m: c(m.group(1), C.B, C.WHITE), text)
        # Bold
        text = re.sub(r'\*\*(.+?)\*\*',     lambda m: c(m.group(1), C.B, C.WHITE),  text)
        # Italic
        text = re.sub(r'\*(.+?)\*',          lambda m: c(m.group(1), C.D, C.WHITE),  text)
        # Inline code
        text = re.sub(r'`(.+?)`',            lambda m: c(m.group(1), C.YELLOW),       text)
        return text


# ─────────────────────────────────────────────────────────────────────────────
# GENERATION SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
class Settings:
    FIELDS = {
        "temperature": (float, 0.8,  "Randomness (0.01–2.0)"),
        "top_p":       (float, 0.92, "Nucleus sampling (0.01–1.0)"),
        "top_k":       (int,   50,   "Top-K candidates (1–500)"),
        "max_tokens":  (int,   512,  "Max new tokens (1–4096)"),
        "rep_penalty": (float, 1.15, "Repetition penalty (1.0 = off)"),
        "stream":      (bool,  True, "Stream tokens in real time"),
    }

    def __init__(self):
        for k, (typ, default, _) in self.FIELDS.items():
            setattr(self, k, default)

    def set(self, key: str, val: str) -> bool:
        if key not in self.FIELDS:
            return False
        typ = self.FIELDS[key][0]
        try:
            if typ == bool:
                setattr(self, key, val.lower() in ("1","true","yes","on"))
            else:
                setattr(self, key, typ(val))
            return True
        except ValueError:
            return False

    def print(self):
        print(f"\n{c('  Generation Settings', C.B, C.CYAN)}")
        print(f"  {'─'*46}")
        for k, (typ, _, desc) in self.FIELDS.items():
            val = getattr(self, k)
            print(f"  {c(k+':',C.YELLOW):<26} {c(val, C.WHITE):<14} {c(desc, C.GRAY)}")
        print()

    def to_gen_kwargs(self) -> Dict:
        return {"temperature": self.temperature, "top_p": self.top_p,
                "top_k": self.top_k, "max_new_tokens": self.max_tokens,
                "repetition_penalty": self.rep_penalty}


# ─────────────────────────────────────────────────────────────────────────────
# CONVERSATION
# ─────────────────────────────────────────────────────────────────────────────
class Conversation:
    def __init__(self, system: str):
        self.system   = system
        self.messages: List[Dict] = []
        self.turns    = 0

    def add(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})
        if role == "assistant": self.turns += 1

    def build(self) -> List[Dict]:
        return [{"role": "system", "content": self.system}] + self.messages

    def clear(self):
        self.messages = []; self.turns = 0

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"system": self.system, "messages": self.messages}, f, indent=2, ensure_ascii=False)
        print(f"\n  {c('Saved →', C.GREEN)} {path}\n")

    def load(self, path: str):
        with open(path, encoding="utf-8") as f: data = json.load(f)
        self.system   = data.get("system", self.system)
        self.messages = data.get("messages", [])
        self.turns    = sum(1 for m in self.messages if m["role"] == "assistant")
        print(f"\n  {c('Loaded ←', C.GREEN)} {path}  ({self.turns} turns)\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLI
# ─────────────────────────────────────────────────────────────────────────────
class CLI:
    def __init__(self, args):
        self.args    = args
        self.s       = Settings()
        self.conv    = Conversation(
            "You are MyAI, a helpful, accurate, and friendly AI assistant. "
            "Answer clearly and thoroughly. Use markdown formatting when helpful."
        )
        self.engine  = None
        self._setup_readline()

    # ── Readline for input history (optional) ─────────────────────────────────
    def _setup_readline(self):
        try:
            import readline
            h = Path.home() / ".myai_history"
            if h.exists(): readline.read_history_file(str(h))
            import atexit; atexit.register(readline.write_history_file, str(h))
        except Exception:
            pass   # readline not available on Windows without pyreadline

    # ── Load model ────────────────────────────────────────────────────────────
    def load_model(self):
        print(f"\n  {c('Loading model...', C.CYAN)}")
        try:
            from config import MODEL_SIZES, InferenceConfig
            from model import LanguageModel
            from tokenizer import BPETokenizer
            from inference import InferenceEngine
            from dataset import SAMPLE_PRETRAIN_DATA

            ckpt = self.args.checkpoint
            if ckpt and Path(ckpt).exists():
                model = LanguageModel.from_pretrained(ckpt, device="cpu")
            else:
                size  = self.args.model_size or "nano"
                print(f"  {c('[!]', C.YELLOW)} No checkpoint — using {size} model (random weights).")
                print(f"  {c('[!]', C.YELLOW)} Responses will be gibberish until you train first.")
                cfg   = MODEL_SIZES[size]
                model = LanguageModel(cfg)

            tp = getattr(self.args, "tokenizer", None) or "tokenizer"
            if Path(tp).exists() and (Path(tp)/"vocab.json").exists():
                tok = BPETokenizer.load(tp)
            else:
                print(f"  {c('[!]', C.YELLOW)} No tokenizer found. Building minimal demo tokenizer...")
                tok = BPETokenizer()
                tok.train(SAMPLE_PRETRAIN_DATA * 10, vocab_size=2000, min_frequency=1, verbose=False)

            icfg       = InferenceConfig(**self.s.to_gen_kwargs())
            self.engine = InferenceEngine(model, tok, config=icfg,
                                          device=getattr(self.args, "device", "auto") or "auto")

            print(f"  {c('✓ Model ready', C.GREEN)} "
                  f"| params={model.num_parameters()/1e6:.1f}M "
                  f"| vocab={tok.vocab_size:,} "
                  f"| device={self.engine.device}\n")
        except Exception as e:
            print(f"\n  {c('ERROR: ' + str(e), C.RED)}")
            import traceback; traceback.print_exc()
            sys.exit(1)

    # ── Generate ──────────────────────────────────────────────────────────────
    def generate(self, user_text: str) -> str:
        msgs   = self.conv.build() + [{"role": "user", "content": user_text}]
        prompt = self.engine.tokenizer.apply_chat_template(msgs)
        kwargs = self.s.to_gen_kwargs()

        print(f"\n  {c('MyAI', C.B, C.PURPLE)}  {c(time.strftime('%H:%M'), C.GRAY)}")
        print()

        full_resp = ""
        t0        = time.time()
        n_toks    = 0

        if self.s.stream:
            import torch
            ids  = self.engine.tokenizer.encode(prompt, add_bos=True)
            tens = torch.tensor([ids], dtype=torch.long, device=self.engine.device)
            from config import InferenceConfig
            cfg  = InferenceConfig(**kwargs)
            print("  ", end="", flush=True)
            for tok in self.engine._run(tens, cfg):
                print(tok, end="", flush=True)
                full_resp += tok
                n_toks    += 1
            print()
        else:
            full_resp = self.engine.generate(prompt, stream=False, **kwargs)
            n_toks    = len(self.engine.tokenizer.encode(full_resp))
            TerminalRenderer.render(full_resp)

        elapsed = max(time.time() - t0, 1e-6)
        print(f"\n  {c(f'[{n_toks} tokens · {elapsed:.1f}s · {n_toks/elapsed:.1f} tok/s]', C.GRAY)}")
        return full_resp

    # ── Command handler ───────────────────────────────────────────────────────
    def handle_cmd(self, raw: str) -> bool:
        """Handle /command. Returns False to exit."""
        parts = raw.strip().split(maxsplit=2)
        cmd   = parts[0].lower()
        arg1  = parts[1] if len(parts) > 1 else ""
        arg2  = parts[2] if len(parts) > 2 else ""

        if cmd in ("/quit", "/exit", "/q", "/bye"):
            return False

        elif cmd == "/help":
            print(HELP)

        elif cmd == "/clear":
            self.conv.clear()
            os.system("cls" if sys.platform == "win32" else "clear")
            print(BANNER)
            print(f"  {c('Conversation cleared.', C.GREEN)}\n")

        elif cmd == "/history":
            if not self.conv.messages:
                print(f"\n  {c('(empty)', C.GRAY)}\n")
            else:
                print(f"\n{c('  Conversation History', C.B, C.CYAN)}")
                for i, m in enumerate(self.conv.messages):
                    role   = c(m["role"].upper(), C.BLUE if m["role"]=="user" else C.PURPLE)
                    snippet= m["content"][:90].replace("\n"," ")
                    ellip  = "..." if len(m["content"]) > 90 else ""
                    print(f"  {i+1:>2}. {role}: {snippet}{ellip}")
                print()

        elif cmd == "/settings":
            self.s.print()
            print(f"  {c('Usage: /set <key> <value>', C.GRAY)}\n")

        elif cmd == "/set":
            if not arg1 or not arg2:
                print(f"\n  {c('Usage: /set <key> <value>', C.YELLOW)}\n")
            elif self.s.set(arg1, arg2):
                print(f"\n  {c('✓ Set', C.GREEN)} {arg1} = {arg2}\n")
            else:
                print(f"\n  {c('✗ Unknown key or bad value:', C.RED)} {arg1}\n")
                print(f"  Valid keys: {', '.join(self.s.FIELDS)}\n")

        elif cmd == "/info":
            if self.engine:
                m = self.engine.model
                print(f"\n{c('  Model Info', C.B, C.CYAN)}")
                print(f"  {'─'*40}")
                rows = [
                    ("Parameters",   f"{m.num_parameters()/1e6:.2f}M"),
                    ("Hidden dim",   m.cfg.hidden_dim),
                    ("Layers",       m.cfg.num_layers),
                    ("Attn heads Q", m.cfg.num_heads),
                    ("Attn heads KV",m.cfg.num_kv_heads),
                    ("FFN dim",      m.cfg.ffn_hidden_dim()),
                    ("Vocab size",   f"{m.cfg.vocab_size:,}"),
                    ("Max seq len",  f"{m.cfg.max_seq_len:,}"),
                    ("Device",       self.engine.device),
                ]
                for label, val in rows:
                    print(f"  {c(label+':', C.YELLOW):<28} {c(val, C.WHITE)}")
                print()

        elif cmd == "/benchmark":
            if self.engine:
                print(f"\n  {c('Running benchmark (50 tokens)...', C.CYAN)}")
                bm = self.engine.benchmark(50)
                print(f"  {c('Speed:', C.YELLOW)} {c(bm['tok_per_s'], C.WHITE)} tokens/sec")
                print(f"  {c('Time: ', C.YELLOW)} {bm['seconds']}s for {bm['tokens']} tokens\n")

        elif cmd == "/save":
            fn = arg1 or f"chat_{int(time.time())}.json"
            try:    self.conv.save(fn)
            except Exception as e: print(f"\n  {c('Error: '+str(e), C.RED)}\n")

        elif cmd == "/load":
            if not arg1:
                print(f"\n  {c('Usage: /load <filename>', C.YELLOW)}\n")
            elif not Path(arg1).exists():
                print(f"\n  {c('File not found: '+arg1, C.RED)}\n")
            else:
                try:    self.conv.load(arg1)
                except Exception as e: print(f"\n  {c('Error: '+str(e), C.RED)}\n")

        elif cmd == "/system":
            if arg1:
                self.conv.system = " ".join(parts[1:])
                print(f"\n  {c('✓ System prompt updated.', C.GREEN)}\n")
            else:
                print(f"\n  {c('Current system prompt:', C.YELLOW)}")
                print(f"  {c(self.conv.system, C.GRAY)}\n")

        elif cmd == "/stream":
            self.s.stream = not self.s.stream
            print(f"\n  {c('Streaming:', C.YELLOW)} {c('ON' if self.s.stream else 'OFF', C.WHITE)}\n")

        else:
            print(f"\n  {c('Unknown command: '+cmd, C.RED)}  (type /help)\n")

        return True

    # ── Main REPL ─────────────────────────────────────────────────────────────
    def run(self):
        os.system("cls" if sys.platform == "win32" else "clear")
        print(BANNER)
        self.load_model()
        print(f"  {c('Type your message and press Enter. Type /help for commands.', C.GRAY)}")
        print(f"  {c('─'*52, C.GRAY)}\n")

        while True:
            try:
                raw = input(f"{c('  You', C.B, C.BLUE)} {c('›', C.GRAY)} ").strip()
            except (KeyboardInterrupt, EOFError):
                print(f"\n\n  {c('Goodbye! 👋', C.GRAY)}\n")
                break

            if not raw:
                continue

            if raw.startswith("/"):
                if not self.handle_cmd(raw):
                    print(f"\n  {c('Goodbye! 👋', C.GRAY)}\n")
                    break
                continue

            # Normal message
            print(f"\n  {c('You', C.B, C.BLUE)}  {c(time.strftime('%H:%M'), C.GRAY)}")
            print(f"  {raw}\n")

            self.conv.add("user", raw)
            try:
                response = self.generate(raw)
                self.conv.add("assistant", response)
            except KeyboardInterrupt:
                print(f"\n\n  {c('[Generation stopped]', C.YELLOW)}\n")
            except Exception as e:
                print(f"\n  {c('Error: '+str(e), C.RED)}\n")

    # ── One-shot mode ─────────────────────────────────────────────────────────
    def run_once(self, prompt: str):
        self.load_model()
        self.conv.add("user", prompt)
        response = self.generate(prompt)
        self.conv.add("assistant", response)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def main():
    from config import MODEL_SIZES

    p = argparse.ArgumentParser(
        description="MyAI — Console Chat Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
          Examples:
            python cli.py
            python cli.py --prompt "Explain transformers"
            python cli.py --model small --device cpu
            python cli.py --checkpoint checkpoints/best
            python cli.py --list-sizes
        """)
    )
    p.add_argument("--prompt",      "-p", type=str,   default=None)
    p.add_argument("--model-size",  "-m", type=str,   default="nano",
                   choices=list(MODEL_SIZES.keys()))
    p.add_argument("--checkpoint",  "-c", type=str,   default=None)
    p.add_argument("--tokenizer",   "-t", type=str,   default="tokenizer")
    p.add_argument("--device",      "-d", type=str,   default="auto")
    p.add_argument("--temperature",       type=float,  default=0.8)
    p.add_argument("--top-p",             type=float,  default=0.92)
    p.add_argument("--top-k",             type=int,    default=50)
    p.add_argument("--max-tokens",        type=int,    default=512)
    p.add_argument("--no-stream",         action="store_true")
    p.add_argument("--list-sizes",        action="store_true")
    args = p.parse_args()

    if args.list_sizes:
        print(f"\n{'Size':<10} {'~Params':>9}  {'Hidden':>7}  {'Layers':>7}  {'Heads':>6}")
        print("─" * 50)
        for name, cfg in MODEL_SIZES.items():
            pm = cfg.param_count_estimate() / 1e6
            print(f"{name:<10} {pm:>8.0f}M  {cfg.hidden_dim:>7}  {cfg.num_layers:>7}  {cfg.num_heads:>6}")
        print()
        return

    cli = CLI(args)
    cli.s.temperature = args.temperature
    cli.s.top_p       = args.top_p
    cli.s.top_k       = args.top_k
    cli.s.max_tokens  = args.max_tokens
    cli.s.stream      = not args.no_stream

    if args.prompt:
        cli.run_once(args.prompt)
    else:
        cli.run()


if __name__ == "__main__":
    main()
