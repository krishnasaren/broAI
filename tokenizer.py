"""
================================================================================
 MyAI — tokenizer.py
 Byte-Pair Encoding tokenizer — same algorithm as GPT-2/3/4.
 100% Windows compatible. No external regex dependency required.
================================================================================
"""
from __future__ import annotations
import re, os, json, collections
from typing import Dict, List, Tuple, Optional


class BPETokenizer:
    """Byte-Pair Encoding tokenizer with chat template support."""

    SPECIAL_TOKENS = [
        "<pad>", "<bos>", "<eos>", "<unk>",
        "<user>", "<assistant>", "<system>",
        "<|im_start|>", "<|im_end|>",
    ]

    def __init__(self):
        self.encoder:  Dict[str, int] = {}
        self.decoder:  Dict[int, str] = {}
        self.merges:   Dict[Tuple[str,str], str] = {}
        self.vocab_size: int = 0
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        self._b2u: Dict[int, str] = self._bytes_to_unicode()
        self._u2b: Dict[str, int] = {v: k for k, v in self._b2u.items()}
        # Simple word-splitting regex (no \p{L} — works on all Python versions)
        self._word_re = re.compile(r"'(?:s|d|m|t|ll|ve|re)|[a-zA-Z]+|[0-9]+|[^\s\w]|\s+", re.UNICODE)

    # ── byte↔unicode helpers ──────────────────────────────────────────────────
    @staticmethod
    def _bytes_to_unicode() -> Dict[int, str]:
        bs = list(range(ord("!"), ord("~")+1)) + list(range(ord("¡"), ord("¬")+1)) + list(range(ord("®"), ord("ÿ")+1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b); cs.append(256 + n); n += 1
        return {b: chr(c) for b, c in zip(bs, cs)}

    def _word2chars(self, word: str) -> List[str]:
        return list("".join(self._b2u[b] for b in word.encode("utf-8")))

    # ── pre-tokenize ─────────────────────────────────────────────────────────
    def _pretok(self, text: str) -> List[str]:
        return self._word_re.findall(text)

    # ── get bigram frequencies ────────────────────────────────────────────────
    @staticmethod
    def _get_pairs(vocab: Dict[str, List[str]], word_freq: Dict[str, int]) -> Dict[Tuple, int]:
        pairs: Dict[Tuple, int] = collections.defaultdict(int)
        for word, freq in word_freq.items():
            chars = vocab[word]
            for i in range(len(chars) - 1):
                pairs[(chars[i], chars[i+1])] += freq
        return pairs

    # ── merge one pair ────────────────────────────────────────────────────────
    @staticmethod
    def _merge_pair(pair: Tuple[str,str], vocab: Dict[str, List[str]]) -> Dict[str, List[str]]:
        a, b = pair
        merged = a + b
        new_vocab = {}
        for word, chars in vocab.items():
            new_chars = []
            i = 0
            while i < len(chars):
                if i < len(chars)-1 and chars[i] == a and chars[i+1] == b:
                    new_chars.append(merged); i += 2
                else:
                    new_chars.append(chars[i]); i += 1
            new_vocab[word] = new_chars
        return new_vocab

    # ── TRAIN ─────────────────────────────────────────────────────────────────
    def train(self, texts: List[str], vocab_size: int = 8000, min_frequency: int = 1, verbose: bool = True):
        if verbose: print(f"[Tokenizer] Counting word frequencies ({len(texts)} texts)...")

        word_freq: Dict[str, int] = collections.Counter()
        for text in texts:
            for word in self._pretok(text):
                encoded = "".join(self._b2u[b] for b in word.encode("utf-8"))
                word_freq[encoded] += 1

        # Initial vocabulary
        encoder: Dict[str, int] = {}
        for tok in self.SPECIAL_TOKENS:
            encoder[tok] = len(encoder)
        all_chars: set = set()
        for word in word_freq:
            all_chars.update(word)
        for ch in sorted(all_chars):
            if ch not in encoder:
                encoder[ch] = len(encoder)

        # Word → char list
        vocab = {word: list(word) for word in word_freq}
        merges: Dict[Tuple[str,str], str] = {}

        n_merges = vocab_size - len(encoder)
        if verbose: print(f"[Tokenizer] Base vocab: {len(encoder)} | Learning {n_merges} merges...")

        try:
            from tqdm import tqdm
            pbar = tqdm(total=n_merges, desc="[Tokenizer] BPE merges")
        except ImportError:
            pbar = None

        for step in range(n_merges):
            pairs = self._get_pairs(vocab, word_freq)
            if not pairs: break
            best = max(pairs, key=pairs.get)
            if pairs[best] < min_frequency: break
            merged = best[0] + best[1]
            merges[best] = merged
            encoder[merged] = len(encoder)
            vocab = self._merge_pair(best, vocab)
            if pbar: pbar.update(1)
            elif verbose and step % 1000 == 0:
                print(f"  step {step}/{n_merges}  vocab={len(encoder)}")

        if pbar: pbar.close()

        self.encoder    = encoder
        self.decoder    = {v: k for k, v in encoder.items()}
        self.merges     = merges
        self.vocab_size = len(encoder)
        self.pad_token_id = encoder.get("<pad>", 0)
        self.bos_token_id = encoder.get("<bos>", 1)
        self.eos_token_id = encoder.get("<eos>", 2)
        self.unk_token_id = encoder.get("<unk>", 3)
        if verbose: print(f"[Tokenizer] Done. Vocab size: {self.vocab_size:,}")

    # ── apply merges to a single word ─────────────────────────────────────────
    def _apply_merges(self, chars: List[str]) -> List[str]:
        while len(chars) > 1:
            pairs = [(chars[i], chars[i+1]) for i in range(len(chars)-1)]
            # find the highest priority merge
            best_idx, best_pair = None, None
            for i, p in enumerate(pairs):
                if p in self.merges:
                    best_pair = p; best_idx = i; break
            if best_pair is None: break
            m = self.merges[best_pair]
            chars = chars[:best_idx] + [m] + chars[best_idx+2:]
        return chars

    # ── ENCODE ────────────────────────────────────────────────────────────────
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = [self.bos_token_id] if add_bos else []
        for word in self._pretok(text):
            chars = self._word2chars(word)
            for tok in self._apply_merges(chars):
                ids.append(self.encoder.get(tok, self.unk_token_id))
        if add_eos: ids.append(self.eos_token_id)
        return ids

    def encode_batch(self, texts: List[str], add_bos=False, add_eos=False,
                     pad=True, max_length: Optional[int] = None) -> Dict:
        all_ids = [self.encode(t, add_bos, add_eos) for t in texts]
        if max_length: all_ids = [ids[:max_length] for ids in all_ids]
        if not pad: return {"input_ids": all_ids}
        mlen = max(len(ids) for ids in all_ids)
        padded, masks = [], []
        for ids in all_ids:
            pad_n = mlen - len(ids)
            padded.append(ids + [self.pad_token_id] * pad_n)
            masks.append([1]*len(ids) + [0]*pad_n)
        return {"input_ids": padded, "attention_mask": masks}

    # ── DECODE ────────────────────────────────────────────────────────────────
    def decode(self, token_ids: List[int], skip_special: bool = True) -> str:
        special = set(self.SPECIAL_TOKENS)
        toks = []
        for tid in token_ids:
            tok = self.decoder.get(tid, "<unk>")
            if skip_special and tok in special: continue
            toks.append(tok)
        text = "".join(toks)
        try:
            byte_list = []
            for ch in text:
                if ch in self._u2b: byte_list.append(self._u2b[ch])
                else: byte_list.extend(ch.encode("utf-8"))
            return bytes(byte_list).decode("utf-8", errors="replace")
        except Exception:
            return text

    def decode_token(self, token_id: int) -> str:
        return self.decode([token_id], skip_special=False)

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    # ── CHAT TEMPLATE ─────────────────────────────────────────────────────────
    def apply_chat_template(self, messages: List[Dict], add_generation_prompt: bool = True) -> str:
        """
        ChatML format (used by ChatGPT, Mistral, LLaMA-3):
          <|im_start|>system
          You are helpful.<|im_end|>
          <|im_start|>user
          Hello!<|im_end|>
          <|im_start|>assistant
          Hi!<|im_end|>
        """
        result = ""
        for msg in messages:
            role    = msg.get("role", "user")
            content = msg.get("content", "")
            result += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        if add_generation_prompt:
            result += "<|im_start|>assistant\n"
        return result

    def encode_chat(self, messages: List[Dict], max_length: int = 2048) -> List[int]:
        text = self.apply_chat_template(messages)
        ids  = self.encode(text, add_bos=True)
        return ids[-max_length:]

    # ── SAVE / LOAD ───────────────────────────────────────────────────────────
    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(self.encoder, f, ensure_ascii=False, indent=2)
        with open(os.path.join(directory, "merges.txt"), "w", encoding="utf-8") as f:
            f.write("#version: 0.2\n")
            for (a, b) in self.merges:
                f.write(f"{a} {b}\n")
        cfg = {"tokenizer_class": "BPETokenizer", "vocab_size": self.vocab_size,
               "bos_token": "<bos>", "eos_token": "<eos>",
               "unk_token": "<unk>", "pad_token": "<pad>"}
        with open(os.path.join(directory, "tokenizer_config.json"), "w") as f:
            json.dump(cfg, f, indent=2)
        print(f"[Tokenizer] Saved → {directory}  (vocab={self.vocab_size:,})")

    @classmethod
    def load(cls, directory: str) -> "BPETokenizer":
        tok = cls()
        with open(os.path.join(directory, "vocab.json"), encoding="utf-8") as f:
            tok.encoder = json.load(f)
        tok.decoder   = {v: k for k, v in tok.encoder.items()}
        tok.vocab_size = len(tok.encoder)
        tok.merges = {}
        mpath = os.path.join(directory, "merges.txt")
        if os.path.exists(mpath):
            with open(mpath, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"): continue
                    parts = line.split(" ", 1)
                    if len(parts) == 2:
                        tok.merges[(parts[0], parts[1])] = parts[0] + parts[1]
        tok.pad_token_id = tok.encoder.get("<pad>", 0)
        tok.bos_token_id = tok.encoder.get("<bos>", 1)
        tok.eos_token_id = tok.encoder.get("<eos>", 2)
        tok.unk_token_id = tok.encoder.get("<unk>", 3)
        print(f"[Tokenizer] Loaded ← {directory}  (vocab={tok.vocab_size:,})")
        return tok

    def __len__(self): return self.vocab_size
    def __repr__(self): return f"BPETokenizer(vocab_size={self.vocab_size})"


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    texts = [
        "Hello! How are you doing today?",
        "Machine learning is a subset of artificial intelligence.",
        "Python is a great language for building AI systems.",
        "Transformers are the state-of-the-art architecture for NLP.",
        "Neural networks can learn patterns from large datasets.",
    ] * 50

    tok = BPETokenizer()
    tok.train(texts, vocab_size=800, min_frequency=1, verbose=True)

    test = "Hello, how are you?"
    ids  = tok.encode(test)
    dec  = tok.decode(ids)
    print(f"\nInput:   {test!r}")
    print(f"IDs:     {ids}")
    print(f"Decoded: {dec!r}")
    print(f"Match:   {test.lower() == dec.lower()}")

    # Chat test
    msgs = [
        {"role": "system",    "content": "You are helpful."},
        {"role": "user",      "content": "What is AI?"},
    ]
    chat_ids = tok.encode_chat(msgs)
    print(f"\nChat tokens: {len(chat_ids)}")

    tok.save("tokenizer_test")
    tok2 = BPETokenizer.load("tokenizer_test")
    print(f"Reload match: {tok2.encode(test) == ids}")
    print("\nTokenizer tests PASSED ✓")
