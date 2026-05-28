
"""
================================================================================
 MyAI — dataset.py
 Rich built-in training data + file loaders for pretrain / SFT / RLHF.
 Windows-safe. No multiprocessing.
================================================================================
"""
from __future__ import annotations
import os, json, random
from pathlib import Path
from typing import List, Dict, Optional
import torch
from torch.utils.data import Dataset, DataLoader

# ─────────────────────────────────────────────────────────────────────────────
# LARGE BUILT-IN DATASET  (use this when you have no external data)
# Over 3000 tokens of diverse, high-quality content for bootstrapping.
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_PRETRAIN_DATA = [
    # AI & Machine Learning
    "Artificial intelligence is the simulation of human intelligence processes by computer systems. These processes include learning, reasoning, and self-correction. AI applications include expert systems, natural language processing, speech recognition, and machine vision. Machine learning is a subset of AI that gives systems the ability to automatically learn and improve from experience without being explicitly programmed.",

    "Deep learning is part of a broader family of machine learning methods based on artificial neural networks with representation learning. Learning can be supervised, semi-supervised or unsupervised. Deep learning architectures such as deep neural networks, recurrent neural networks, and convolutional neural networks have been applied to fields including computer vision, speech recognition, natural language processing, and bioinformatics.",

    "A transformer is a deep learning model that adopts the mechanism of self-attention, differentially weighting the significance of each part of the input data. It is used primarily in the fields of natural language processing and computer vision. Transformers were introduced in 2017 in the paper Attention Is All You Need. Unlike recurrent neural networks, transformers process all tokens in parallel using self-attention mechanisms.",

    "Gradient descent is an optimization algorithm used to minimize a function by iteratively moving in the direction of steepest descent. In machine learning, gradient descent is used to update the parameters of a model. The learning rate determines the size of the steps taken towards the minimum. Stochastic gradient descent uses a single or small batch of training examples rather than the full dataset.",

    "Backpropagation is a method used to calculate the gradient of the loss function with respect to the weights of a neural network. The algorithm works by computing the gradient layer by layer, from the output back to the input. This allows the network to learn by adjusting its weights to minimize the difference between predicted and actual outputs.",

    "The attention mechanism allows a model to focus on relevant parts of the input when producing an output. In transformers, multi-head attention runs multiple attention operations in parallel, allowing the model to jointly attend to information from different representation subspaces. The query, key, and value matrices are learned during training.",

    "Large language models are neural networks with billions of parameters trained on vast text corpora. They are pre-trained on next-token prediction tasks, then fine-tuned on instruction-following data. Techniques like RLHF align these models with human preferences. Examples include GPT-4, Claude, LLaMA, and Gemini.",

    "Reinforcement learning from human feedback is a technique to align language models with human preferences. First a supervised model is trained on demonstrations. Then a reward model is trained on human preference comparisons. Finally the language model is fine-tuned using PPO to maximize the reward signal while staying close to the original model.",

    "Tokenization is the process of converting text into a sequence of tokens. Byte-pair encoding is a tokenization algorithm that iteratively merges the most frequent adjacent pair of bytes or characters. BPE is used by GPT-2, GPT-3, GPT-4, and many other modern language models. The vocabulary size is typically between 32000 and 100000 tokens.",

    "Overfitting occurs when a model learns the training data too well, including its noise, and performs poorly on new unseen data. Regularization techniques like dropout, weight decay, and early stopping help prevent overfitting. Cross-validation is used to assess how well a model generalizes to an independent dataset.",

    # Programming & Computer Science
    "Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code readability using significant indentation. Python is dynamically typed and garbage-collected. It supports multiple programming paradigms including structured, object-oriented and functional programming. Python is widely used in data science, machine learning, web development, and automation.",

    "A neural network in Python using PyTorch is created by defining a class that inherits from torch.nn.Module. The forward method defines the computation. Layers like Linear, Conv2d, and Embedding are used to build the network. The model is trained by computing loss, calling backward to compute gradients, and using an optimizer to update weights.",

    "Git is a distributed version control system used to track changes in source code during software development. Key commands include git init to create a repository, git add to stage changes, git commit to save changes, git push to upload to a remote, and git pull to download changes. Branching allows parallel development without affecting the main codebase.",

    "Object-oriented programming organizes code into objects that contain data and methods. The four main principles are encapsulation, abstraction, inheritance, and polymorphism. Encapsulation bundles data with methods. Inheritance allows classes to inherit properties from parent classes. Polymorphism allows objects of different types to be treated as instances of a common type.",

    "REST APIs use HTTP methods to perform operations on resources. GET retrieves data, POST creates new resources, PUT updates existing resources, and DELETE removes resources. APIs return JSON or XML responses. Authentication is handled through API keys, JWT tokens, or OAuth. FastAPI is a modern Python framework for building REST APIs.",

    "SQL is a standard language for managing relational databases. SELECT retrieves data, INSERT adds new rows, UPDATE modifies existing rows, and DELETE removes rows. JOINs combine data from multiple tables. Indexes improve query performance. Transactions ensure data consistency with ACID properties: atomicity, consistency, isolation, durability.",

    "Docker containerizes applications with all their dependencies, ensuring consistency across environments. A Dockerfile defines the container image. docker build creates an image, docker run starts a container, and docker-compose manages multi-container applications. Containers are lightweight compared to virtual machines because they share the host operating system kernel.",

    "Algorithms are step-by-step procedures for solving problems. Time complexity measures how execution time grows with input size, expressed using Big O notation. O(1) is constant, O(log n) is logarithmic, O(n) is linear, O(n log n) is common for sorting, and O(n squared) is quadratic. Space complexity measures memory usage.",

    # Mathematics
    "Calculus is the mathematical study of continuous change. Differential calculus concerns instantaneous rates of change and slopes of curves. Integral calculus concerns the accumulation of quantities and areas under curves. The fundamental theorem of calculus links differentiation and integration. Calculus is essential for understanding machine learning optimization.",

    "Linear algebra studies vector spaces and linear transformations. Vectors are one-dimensional arrays of numbers. Matrices are two-dimensional arrays. Matrix multiplication combines transformations. Eigenvalues and eigenvectors describe how transformations scale and rotate vectors. Linear algebra underpins neural network computations through matrix operations.",

    "Statistics provides tools for analyzing and interpreting data. Mean is the average, median is the middle value, and mode is the most frequent value. Standard deviation measures spread. Probability distributions describe possible outcomes. Hypothesis testing assesses whether observed data supports a claim. Bayesian statistics updates beliefs based on evidence.",

    # Science
    "The universe is approximately 13.8 billion years old and began with the Big Bang. It contains over two trillion galaxies, each containing billions of stars. The observable universe spans 93 billion light-years in diameter. Dark matter and dark energy make up 95 percent of the universe, with ordinary matter comprising only 5 percent.",

    "DNA is a molecule that carries genetic information in living organisms. It consists of two strands forming a double helix. Each strand is made of nucleotides containing a phosphate group, deoxyribose sugar, and one of four bases: adenine, thymine, guanine, or cytosine. Adenine pairs with thymine and guanine pairs with cytosine.",

    "Climate change refers to long-term shifts in global temperatures and weather patterns. Human activities since the industrial revolution have been the main driver, primarily through burning fossil fuels which releases greenhouse gases. Carbon dioxide, methane, and nitrous oxide trap heat in the atmosphere, causing global warming.",

    "Quantum mechanics describes the behavior of matter and energy at the atomic and subatomic level. Particles exhibit wave-particle duality. The uncertainty principle states that position and momentum cannot both be precisely measured simultaneously. Quantum entanglement links particles so that measuring one instantly affects the other regardless of distance.",

    # History & Society
    "The Industrial Revolution began in Britain in the late 18th century and transformed society from agrarian to manufacturing economies. Steam power, mechanized textile production, and iron manufacturing drove rapid growth. The revolution spread to Europe and North America, fundamentally changing labor, urbanization, and living standards.",

    "The internet was developed from ARPANET in the 1960s and became publicly accessible in the 1990s. The World Wide Web, created by Tim Berners-Lee in 1989, made the internet accessible through browsers. Email, e-commerce, social media, and streaming have transformed communication, commerce, and entertainment globally.",

    "Democracy is a system of government where citizens exercise power by voting. Representative democracy elects officials to govern. Direct democracy allows citizens to vote on laws directly. Key principles include rule of law, separation of powers, protection of civil liberties, and free and fair elections. The concept originated in ancient Athens.",

    # Language & Communication
    "Natural language processing enables computers to understand, interpret, and generate human language. Key tasks include text classification, named entity recognition, machine translation, question answering, and text generation. Modern NLP uses transformer-based models pre-trained on large text corpora and fine-tuned for specific tasks.",

    "Writing clearly requires organizing ideas logically, using precise vocabulary, and adapting to the audience. A strong essay has an introduction that states the thesis, body paragraphs that support it with evidence, and a conclusion that summarizes the argument. Active voice is generally preferred over passive voice for clarity.",

    "Human languages share universal features including nouns, verbs, and syntax rules. Language acquisition in children follows predictable stages from babbling to full sentences. Languages evolve through vocabulary borrowing, sound shifts, and grammatical changes. Approximately 7000 languages are spoken worldwide, though many are endangered.",
]

SAMPLE_SFT_DATA = [
    {"messages": [
        {"role": "system", "content": "You are MyAI, a helpful, accurate, and friendly AI assistant."},
        {"role": "user", "content": "What is machine learning and how does it work?"},
        {"role": "assistant", "content": "Machine learning (ML) is a branch of artificial intelligence where systems **learn from data** rather than being explicitly programmed with rules.\n\n**How it works:**\n1. **Data collection** — gather labeled examples (e.g., emails labeled spam/not-spam)\n2. **Model training** — the algorithm finds patterns by adjusting internal parameters (weights) to minimize errors\n3. **Evaluation** — test the model on unseen data to measure accuracy\n4. **Prediction** — deploy the model to make predictions on new inputs\n\n**Three main types:**\n- **Supervised learning** — learns from labeled data (classification, regression)\n- **Unsupervised learning** — finds patterns in unlabeled data (clustering, dimensionality reduction)\n- **Reinforcement learning** — learns by trial and error with rewards (game AI, robotics)\n\n**Real-world examples:** spam detection, image recognition, recommendation systems, language translation, and AI assistants like me."}
    ]},
    {"messages": [
        {"role": "system", "content": "You are MyAI, a helpful, accurate, and friendly AI assistant."},
        {"role": "user", "content": "Write a Python function to find all prime numbers up to n using the Sieve of Eratosthenes."},
        {"role": "assistant", "content": "Here's an efficient implementation of the Sieve of Eratosthenes:\n\n```python\ndef sieve_of_eratosthenes(n: int) -> list[int]:\n    \"\"\"\n    Find all prime numbers up to n.\n    Time complexity: O(n log log n)\n    Space complexity: O(n)\n    \"\"\"\n    if n < 2:\n        return []\n    \n    # Start by assuming all numbers are prime\n    is_prime = [True] * (n + 1)\n    is_prime[0] = is_prime[1] = False  # 0 and 1 are not prime\n    \n    p = 2\n    while p * p <= n:\n        if is_prime[p]:\n            # Mark all multiples of p as not prime\n            # Start from p*p since smaller multiples already marked\n            for multiple in range(p * p, n + 1, p):\n                is_prime[multiple] = False\n        p += 1\n    \n    return [i for i in range(2, n + 1) if is_prime[i]]\n\n\n# Examples\nprint(sieve_of_eratosthenes(30))\n# Output: [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]\n\nprint(f\"Primes up to 100: {len(sieve_of_eratosthenes(100))} primes\")\n# Output: Primes up to 100: 25 primes\n```\n\n**How it works:**\n1. Create a boolean array, initially all `True`\n2. Mark 0 and 1 as not prime\n3. For each prime `p`, mark all multiples of `p` starting from `p²` as not prime\n4. Collect all positions that remain `True`\n\nThe key optimization is starting from `p²` — all smaller multiples have already been marked by smaller primes."}
    ]},
    {"messages": [
        {"role": "system", "content": "You are MyAI, a helpful, accurate, and friendly AI assistant."},
        {"role": "user", "content": "Explain how transformers and the attention mechanism work."},
        {"role": "assistant", "content": "Transformers are the architecture powering GPT-4, Claude, Gemini, and virtually all modern AI. Here's how they work:\n\n## The Core Idea: Self-Attention\n\nWhen a transformer processes a sentence, each word looks at **every other word** to understand context. In `The bank by the river`, `bank` attends strongly to `river` to know it means a riverbank, not a financial institution.\n\n**Attention formula:**\n```\nAttention(Q, K, V) = softmax(QK^T / √d_k) × V\n```\n- **Q (Query)** — what this token is looking for\n- **K (Key)** — what each token offers\n- **V (Value)** — what information to extract\n\n## Key Components\n\n**1. Token Embedding** — converts words to dense vectors\n\n**2. Positional Encoding (RoPE)** — adds position info since attention has no inherent order\n\n**3. Multi-Head Attention** — runs several attention operations in parallel:\n   - Head 1 might track subject-verb agreement\n   - Head 2 might track coreference (who `he` refers to)\n   - Head 3 might track sentiment\n\n**4. Feed-Forward Network (SwiGLU)** — applies non-linear transformation to each position\n\n**5. RMSNorm + Residual Connections** — stabilise training, preserve information flow\n\n## Why Transformers Dominate\n- Process **all tokens in parallel** (unlike RNNs which are sequential)\n- Scale extremely well — more data + compute = better model\n- Capture **long-range dependencies** effortlessly\n- Pre-train once on massive data, fine-tune cheaply for any task"}
    ]},
    {"messages": [
        {"role": "system", "content": "You are MyAI, a helpful, accurate, and friendly AI assistant."},
        {"role": "user", "content": "What is gradient descent and why is Adam optimizer better than basic SGD?"},
        {"role": "assistant", "content": "## Gradient Descent\n\nGradient descent minimises the loss function by iteratively stepping in the direction of steepest decrease.\n\n```\nnew_weights = old_weights - learning_rate × gradient\n```\n\nImagine standing on a hilly landscape in fog — you feel the slope under your feet and take a step downhill. Repeat until you reach a valley (minimum loss).\n\n## SGD vs Adam\n\n**Basic SGD:**\n```python\nfor batch in data:\n    grad = compute_gradient(batch)\n    weights -= lr * grad\n```\nProblems:\n- Same learning rate for all parameters\n- Can oscillate in narrow valleys\n- Sensitive to learning rate choice\n- Slow convergence\n\n**Adam (Adaptive Moment Estimation):**\n```python\nm = beta1 * m + (1 - beta1) * grad        # momentum (1st moment)\nv = beta2 * v + (1 - beta2) * grad**2     # velocity (2nd moment)\nm_hat = m / (1 - beta1**t)               # bias correction\nv_hat = v / (1 - beta2**t)\nweights -= lr * m_hat / (sqrt(v_hat) + eps)\n```\n\nAdam advantages:\n- **Adaptive learning rates** — each parameter gets its own effective learning rate\n- **Momentum** — smooths out noisy gradients\n- **Works out of the box** — default settings (lr=1e-3, β₁=0.9, β₂=0.999) work for most tasks\n\n**AdamW** adds proper weight decay (used by all modern LLMs):\n```python\n# Weight decay applied to weights directly, not through gradient\nweights = weights * (1 - lr * weight_decay) - lr * m_hat / (sqrt(v_hat) + eps)\n```\n\n**Rule of thumb:** Use AdamW for transformers, SGD+momentum for CNNs."}
    ]},
    {"messages": [
        {"role": "system", "content": "You are MyAI, a helpful, accurate, and friendly AI assistant."},
        {"role": "user", "content": "How do I reverse a string and check if it's a palindrome in Python?"},
        {"role": "assistant", "content": "```python\n# Reverse a string — 3 ways\ntext = \"Hello, World!\"\n\n# Method 1: Slicing (fastest, most Pythonic)\nreversed1 = text[::-1]\nprint(reversed1)  # !dlroW ,olleH\n\n# Method 2: reversed() + join\nreversed2 = \"\".join(reversed(text))\nprint(reversed2)  # !dlroW ,olleH\n\n# Method 3: Loop\ndef reverse_string(s: str) -> str:\n    result = \"\"\n    for char in s:\n        result = char + result\n    return result\n\n\n# Check palindrome\ndef is_palindrome(s: str) -> bool:\n    \"\"\"\n    Returns True if s reads the same forwards and backwards.\n    Ignores case and non-alphanumeric characters.\n    \"\"\"\n    # Clean: lowercase and keep only letters/digits\n    cleaned = \"\".join(c.lower() for c in s if c.isalnum())\n    return cleaned == cleaned[::-1]\n\n\n# Tests\ntest_cases = [\n    \"racecar\",\n    \"A man a plan a canal Panama\",\n    \"Hello\",\n    \"Was it a car or a cat I saw\",\n    \"12321\",\n]\n\nfor word in test_cases:\n    result = \"✓ palindrome\" if is_palindrome(word) else \"✗ not palindrome\"\n    print(f\"{word!r:40} → {result}\")\n```\n\n**Output:**\n```\n'racecar'                                → ✓ palindrome\n'A man a plan a canal Panama'            → ✓ palindrome\n'Hello'                                  → ✗ not palindrome\n'Was it a car or a cat I saw'            → ✓ palindrome\n'12321'                                  → ✓ palindrome\n```\n\n**Key insight:** `s[::-1]` is the idiomatic Python way to reverse — it's concise, fast (implemented in C), and readable once you know the pattern."}
    ]},
    {"messages": [
        {"role": "system", "content": "You are MyAI, a helpful, accurate, and friendly AI assistant."},
        {"role": "user", "content": "Explain RLHF - Reinforcement Learning from Human Feedback"},
        {"role": "assistant", "content": "## RLHF — How ChatGPT and Claude are Aligned\n\nRLHF is the technique that transforms a raw language model into a helpful assistant. Without it, models just predict text — they might produce harmful, dishonest, or unhelpful responses.\n\n## The 3-Stage Pipeline\n\n**Stage 1 — Pretraining (Self-supervised)**\n- Train on hundreds of billions of tokens of internet text\n- Objective: predict the next token\n- Result: model learns language, knowledge, and reasoning\n- Problem: it's a text predictor, not a helpful assistant\n\n**Stage 2 — Supervised Fine-Tuning (SFT)**\n- Human experts write ideal question-answer pairs\n- Fine-tune the pretrained model on these examples\n- Result: model learns the format of helpful responses\n- Problem: limited by how many human demonstrations you can write\n\n**Stage 3 — RLHF with PPO**\n1. **Collect preferences:** Show two responses to human raters, ask which is better\n2. **Train reward model:** Learn to predict human preference scores\n3. **RL optimization:** Use PPO to maximize reward while a KL penalty prevents the model from drifting too far from the SFT model\n\n```\nFinal reward = reward_model_score - β × KL(policy || reference)\n```\n\n## Why KL Penalty Matters\nWithout it, the model would exploit the reward model — generating nonsense that scores high but isn't actually good. The KL penalty keeps responses coherent.\n\n## Results\nRLHF models are:\n- More helpful and follow instructions better\n- Less likely to generate harmful content\n- More honest about uncertainty\n- Better calibrated to human values\n\nThis is the core alignment technique used by OpenAI (ChatGPT), Anthropic (Claude), and Google (Gemini)."}
    ]},
    {"messages": [
        {"role": "system", "content": "You are MyAI, a helpful, accurate, and friendly AI assistant."},
        {"role": "user", "content": "What are the best practices for training large language models?"},
        {"role": "assistant", "content": "## LLM Training Best Practices\n\n### Data\n- **Quality > Quantity** — curated data beats raw crawl data\n- **Diversity** — mix web text, books, code, scientific papers\n- **Deduplication** — remove near-duplicates to prevent memorisation\n- **Filtering** — remove low-quality, toxic, or personally identifiable content\n- **Tokeniser** — train BPE tokeniser on your data; larger vocab = fewer tokens per sentence\n\n### Model Architecture\n- Use **RMSNorm** instead of LayerNorm (faster, equally effective)\n- Use **RoPE** for position embeddings (generalises beyond training length)\n- Use **SwiGLU** activation in FFN layers (better than ReLU/GELU)\n- Use **Grouped Query Attention** (fewer KV heads → less memory)\n- **Tie embeddings** between input and output for small models\n\n### Training Stability\n- Use **AdamW** optimizer with β₁=0.9, β₂=0.95, weight_decay=0.1\n- **Gradient clipping** at 1.0 prevents exploding gradients\n- **Cosine LR schedule** with 5% warmup\n- Start with **small learning rate**, increase during warmup\n- Use **bfloat16** mixed precision on modern GPUs\n- **Gradient checkpointing** reduces memory at cost of ~30% speed\n\n### Monitoring\n- Watch **training loss** and **validation loss** — large gap = overfitting\n- Track **perplexity** (exp(loss)) — lower is better\n- Monitor **gradient norms** — spikes indicate instability\n- Generate samples regularly to check quality qualitatively\n\n### Common Issues\n| Problem | Symptom | Fix |\n|---------|---------|-----|\n| Gradient explosion | Loss → NaN | Lower LR, clip gradients |\n| Overfitting | Val loss > train loss | More data, dropout, early stopping |\n| Slow convergence | Loss barely decreasing | Higher LR, check data pipeline |\n| OOM | CUDA out of memory | Smaller batch, gradient checkpointing |"}
    ]},
    {"messages": [
        {"role": "system", "content": "You are MyAI, a helpful, accurate, and friendly AI assistant."},
        {"role": "user", "content": "How does the internet work? Explain from HTTP to TCP/IP."},
        {"role": "assistant", "content": "## How the Internet Works — Bottom Up\n\n### Layer 1: Physical\nData travels as electrical signals (copper cables), light pulses (fiber optic), or radio waves (WiFi). Everything digital is ultimately bits — zeros and ones.\n\n### Layer 2: Network — IP (Internet Protocol)\nEvery device has an IP address (like `192.168.1.1`). IP is responsible for **routing packets** from source to destination across networks. It's connectionless — each packet may take a different path.\n\n### Layer 3: Transport — TCP\nTCP (Transmission Control Protocol) ensures **reliable delivery**:\n- Breaks data into packets\n- Numbers packets so they can be reassembled in order\n- Resends lost packets\n- Controls flow so fast senders don't overwhelm slow receivers\n\n**TCP Handshake:**\n```\nClient → SYN     → Server   (\"I want to connect\")\nClient ← SYN-ACK ← Server   (\"OK, connect\")\nClient → ACK     → Server   (\"Connected!\")\n```\n\n### Layer 4: Application — HTTP/HTTPS\nHTTP defines how web browsers and servers communicate.\n\n**When you visit google.com:**\n1. Browser asks DNS: \"What's the IP of google.com?\" → `142.250.80.46`\n2. Browser opens TCP connection to that IP on port 443 (HTTPS)\n3. TLS handshake encrypts the connection\n4. Browser sends: `GET / HTTP/2` \n5. Server responds with HTML\n6. Browser renders the page\n\n**HTTPS** adds TLS encryption using public-key cryptography — your data is encrypted so only the intended server can read it.\n\n### Key Protocols Summary\n| Protocol | Layer | Purpose |\n|----------|-------|---------|\n| HTTP/HTTPS | Application | Web browsing |\n| DNS | Application | Domain name → IP |\n| TCP | Transport | Reliable delivery |\n| UDP | Transport | Fast, unreliable (gaming, video) |\n| IP | Network | Routing between networks |\n| Ethernet/WiFi | Physical | Local network transmission |"}
    ]},
]

SAMPLE_RLHF_DATA = [
    {"prompt": "How do I get better at programming?",
     "chosen": "Here are proven ways to improve:\n\n**1. Build real projects** — Start small (calculator, to-do app) then scale up. Projects force you to solve real problems.\n\n**2. Code every day** — Even 30 minutes daily compounds rapidly. Consistency beats marathon sessions.\n\n**3. Read great code** — Study open-source projects on GitHub. Understanding others' code builds intuition.\n\n**4. Learn debugging deeply** — Master your debugger. This teaches you how code actually executes.\n\n**5. Study algorithms** — LeetCode and HackerRank build problem-solving instincts.\n\n**6. Contribute to open source** — Real-world feedback from experienced developers is invaluable.\n\n**7. Write tests** — Forces you to think about edge cases and correctness.",
     "rejected": "Just keep coding I guess. There is not much else you can do."},
    {"prompt": "What programming language should I learn first?",
     "chosen": "**Python** is the best first language for most people because:\n\n- **Clean syntax** — reads almost like English, easier to learn fundamentals\n- **Huge ecosystem** — data science, web, AI, automation, scripting\n- **Massive community** — answers for every beginner question exist\n- **Immediate usefulness** — can automate tasks, analyse data, build web apps\n- **Professional demand** — used at Google, Netflix, NASA, every major tech company\n\n**Where to start:**\n1. Python.org official tutorial (free)\n2. \"Automate the Boring Stuff with Python\" (free online)\n3. Build a simple project within your first week\n\nIf you specifically want web development, consider JavaScript. For mobile apps, Swift (iOS) or Kotlin (Android). But for learning programming concepts, Python is the clear winner.",
     "rejected": "All languages are the same, just pick one randomly. It does not matter."},
    {"prompt": "Explain what a neural network is.",
     "chosen": "A neural network is a computational model inspired by the human brain, designed to recognise patterns in data.\n\n**Structure:**\n- **Neurons** (nodes) — mathematical units that receive inputs, apply a transformation, and pass output forward\n- **Layers** — neurons are organised in layers: input → hidden → output\n- **Weights** — connections between neurons have learnable strength values\n- **Activation function** — non-linear function (ReLU, Sigmoid) that determines neuron output\n\n**Learning:**\n1. Data is fed through the network (forward pass)\n2. The output is compared to the correct answer using a loss function\n3. The error propagates backward (backpropagation)\n4. Weights are adjusted using gradient descent to reduce error\n5. Repeat for millions of examples until the network learns the pattern\n\n**Example:** An image classifier sees millions of labelled photos. Through training, earlier layers learn to detect edges, middle layers detect shapes, and later layers detect objects like \"cat\" or \"dog\".",
     "rejected": "Neural networks are very complicated and hard to understand. You need a PhD to understand them."},
]


# ─────────────────────────────────────────────────────────────────────────────
# PRE-TRAIN DATASET
# ─────────────────────────────────────────────────────────────────────────────
class PreTrainDataset(Dataset):
    def __init__(self, data_dir: str, tokenizer, seq_len: int = 256,
                 split: str = "train", val_ratio: float = 0.05, seed: int = 42):
        self.seq_len = seq_len
        docs = self._load(data_dir)
        print(f"[Dataset] Tokenising {len(docs)} docs...", end=" ", flush=True)

        all_ids: List[int] = []
        for doc in docs:
            all_ids.extend(tokenizer.encode(doc, add_bos=True, add_eos=True))
        print(f"→ {len(all_ids):,} tokens total")

        # Val split — ensure at least 1 sequence
        n_val = max(seq_len + 1, int(len(all_ids) * val_ratio))
        if split == "val":
            tok_slice = all_ids[:n_val]
        else:
            tok_slice = all_ids[n_val:]

        self.chunks: List[List[int]] = []
        for i in range(0, len(tok_slice) - seq_len - 1, seq_len):
            chunk = tok_slice[i: i + seq_len + 1]
            if len(chunk) == seq_len + 1:
                self.chunks.append(chunk)

        # Guarantee at least 1 chunk even if data is very small
        if not self.chunks and len(all_ids) > seq_len:
            self.chunks.append(all_ids[:seq_len + 1])

        print(f"[Dataset] {split}: {len(self.chunks):,} sequences × {seq_len} tokens")

    def _load(self, data_dir: str) -> List[str]:
        docs = []
        p = Path(data_dir)
        if p.exists():
            for f in p.rglob("*.txt"):
                try: docs.append(f.read_text(encoding="utf-8", errors="replace"))
                except: pass
            for f in p.rglob("*.jsonl"):
                try:
                    with open(f, encoding="utf-8", errors="replace") as fh:
                        for line in fh:
                            try:
                                obj = json.loads(line.strip())
                                t   = obj.get("text") or obj.get("content") or ""
                                if t: docs.append(t)
                            except: pass
                except: pass
        return docs if docs else SAMPLE_PRETRAIN_DATA

    def __len__(self): return len(self.chunks)
    def __getitem__(self, i):
        ids = torch.tensor(self.chunks[i], dtype=torch.long)
        return {"input_ids": ids[:-1], "labels": ids[1:]}


# ─────────────────────────────────────────────────────────────────────────────
# SFT DATASET
# ─────────────────────────────────────────────────────────────────────────────
class SFTDataset(Dataset):
    def __init__(self, data_path: str, tokenizer, max_length: int = 512,
                 split: str = "train", val_ratio: float = 0.1, seed: int = 42):
        self.tok = tokenizer
        self.ml  = max_length
        samples  = self._load(data_path)
        random.seed(seed); random.shuffle(samples)
        n_val    = max(1, int(len(samples) * val_ratio))
        self.samples = samples[n_val:] if split == "train" else samples[:n_val]
        print(f"[SFT Dataset] {split}: {len(self.samples):,} samples")

    def _load(self, path: str) -> List[Dict]:
        p = Path(path)
        if not p.exists(): return list(SAMPLE_SFT_DATA)
        out = []
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    obj = json.loads(line.strip())
                    if "messages" in obj:
                        out.append(obj)
                    elif "instruction" in obj:
                        msgs = []
                        if obj.get("system"): msgs.append({"role":"system","content":obj["system"]})
                        usr = obj["instruction"]
                        if obj.get("input"): usr += "\n\n" + obj["input"]
                        msgs.append({"role":"user","content":usr})
                        msgs.append({"role":"assistant","content":obj.get("output","")})
                        out.append({"messages": msgs})
                except: pass
        return out if out else list(SAMPLE_SFT_DATA)

    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        msgs     = self.samples[i]["messages"]
        full     = self.tok.apply_chat_template(msgs, add_generation_prompt=False)
        full_ids = self.tok.encode(full, add_bos=True)[:self.ml]

        # Build labels: -100 everywhere except assistant responses
        labels = [-100] * len(full_ids)
        text_so_far = ""
        for msg in msgs:
            if msg["role"] == "assistant":
                prefix_len = len(self.tok.encode(text_so_far, add_bos=True))
                resp       = msg["content"] + "<|im_end|>\n"
                resp_ids   = self.tok.encode(resp)
                for j in range(prefix_len, min(prefix_len + len(resp_ids), len(full_ids))):
                    labels[j] = full_ids[j]
            text_so_far += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"

        # If no labels unmasked (too short), unmask the last 10% as fallback
        if all(l == -100 for l in labels):
            start = max(0, len(full_ids) - max(1, len(full_ids) // 10))
            for j in range(start, len(full_ids)):
                labels[j] = full_ids[j]

        return {
            "input_ids": torch.tensor(full_ids[:-1], dtype=torch.long),
            "labels":    torch.tensor(labels[1:],    dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# PREFERENCE DATASET
# ─────────────────────────────────────────────────────────────────────────────
class PreferenceDataset(Dataset):
    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.tok = tokenizer; self.ml = max_length
        p = Path(data_path)
        self.samples = []
        if p.exists():
            with open(p, encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        obj = json.loads(line.strip())
                        if all(k in obj for k in ("prompt","chosen","rejected")):
                            self.samples.append(obj)
                    except: pass
        if not self.samples: self.samples = list(SAMPLE_RLHF_DATA)
        print(f"[Pref Dataset] {len(self.samples):,} preference pairs")

    def _enc(self, prompt, response):
        t = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{response}<|im_end|>"
        ids = self.tok.encode(t, add_bos=True)[:self.ml]
        return {"input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.ones(len(ids), dtype=torch.long)}

    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        s = self.samples[i]
        c = self._enc(s["prompt"], s["chosen"])
        r = self._enc(s["prompt"], s["rejected"])
        return {"chosen_input_ids": c["input_ids"], "chosen_mask": c["attention_mask"],
                "rejected_input_ids": r["input_ids"], "rejected_mask": r["attention_mask"]}


# ─────────────────────────────────────────────────────────────────────────────
# COLLATE FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def pretrain_collate(batch, pad_id=0):
    ids  = torch.stack([b["input_ids"] for b in batch])
    lbls = torch.stack([b["labels"]    for b in batch])
    return {"input_ids": ids, "labels": lbls}

def sft_collate(batch, pad_id=0):
    ml   = max(b["input_ids"].size(0) for b in batch)
    ids  = torch.full((len(batch), ml), pad_id,  dtype=torch.long)
    lbls = torch.full((len(batch), ml), -100,    dtype=torch.long)
    mask = torch.zeros(len(batch), ml,            dtype=torch.long)
    for i, b in enumerate(batch):
        n = b["input_ids"].size(0)
        ids[i,:n]=b["input_ids"]; lbls[i,:n]=b["labels"]; mask[i,:n]=1
    return {"input_ids": ids, "labels": lbls, "attention_mask": mask}

def preference_collate(batch, pad_id=0):
    def pad(seqs):
        ml = max(s.size(0) for s in seqs)
        p  = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
        m  = torch.zeros(len(seqs), ml,           dtype=torch.long)
        for i, s in enumerate(seqs): p[i,:s.size(0)]=s; m[i,:s.size(0)]=1
        return p, m
    ci,cm = pad([b["chosen_input_ids"]   for b in batch])
    ri,rm = pad([b["rejected_input_ids"] for b in batch])
    return {"chosen_input_ids":ci,"chosen_mask":cm,"rejected_input_ids":ri,"rejected_mask":rm}


# ─────────────────────────────────────────────────────────────────────────────
def create_sample_data(output_dir: str = "data"):
    os.makedirs(output_dir, exist_ok=True)
    pt = os.path.join(output_dir, "pretrain.txt")
    with open(pt, "w", encoding="utf-8") as f:
        f.write("\n\n".join(SAMPLE_PRETRAIN_DATA))
    sft_p = os.path.join(output_dir, "sft.jsonl")
    with open(sft_p, "w", encoding="utf-8") as f:
        for s in SAMPLE_SFT_DATA: f.write(json.dumps(s, ensure_ascii=False) + "\n")
    rp = os.path.join(output_dir, "preferences.jsonl")
    with open(rp, "w", encoding="utf-8") as f:
        for s in SAMPLE_RLHF_DATA: f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"[Data] Sample data created in '{output_dir}/'")
    print(f"       {len(SAMPLE_PRETRAIN_DATA)} pretrain docs, {len(SAMPLE_SFT_DATA)} SFT pairs, {len(SAMPLE_RLHF_DATA)} preference pairs")


if __name__ == "__main__":
    if not os.path.exists("data"):
        create_sample_data()
    from tokenizer import BPETokenizer
    tok = BPETokenizer()
    tok.train(SAMPLE_PRETRAIN_DATA, vocab_size=4000, min_frequency=1, verbose=False)
    ds = PreTrainDataset("data", tok, seq_len=128, split="train")
    print(f"Chunks: {len(ds)}, shape: {ds[0]['input_ids'].shape}")
    sft = SFTDataset("data/sft.jsonl", tok, max_length=256)
    print(f"SFT: {len(sft)}")
    print("dataset.py OK")
