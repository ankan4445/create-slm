"""
gpt.py — A character-level GPT you can read top to bottom in one sitting.

This is a from-scratch, decoder-only Transformer (the same family as GPT-2 /
Llama, just tiny). It is deliberately one file with dense comments so you can
see every moving part:

    data  -> tokenizer -> embeddings -> transformer blocks -> logits -> loss
                                                                     |
                                              sampling loop <---------+

Run it:
    python gpt.py            # trains, prints loss, then generates sample text

Everything is CPU-friendly by default. Read the HYPERPARAMETERS section and the
GPT class first; the rest supports those two.

Inspired by Andrej Karpathy's nanoGPT, rewritten with teaching comments.
"""

import os
import sys
import torch
import torch.nn as nn
from torch.nn import functional as F

# Print UTF-8 so non-ASCII text (e.g. Bengali samples) doesn't crash on consoles
# that default to a legacy codec like Windows cp1252.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

# -----------------------------------------------------------------------------
# 0. REPRODUCIBILITY
# A fixed seed means you get the same "random" numbers every run, so results are
# comparable while you experiment.
# -----------------------------------------------------------------------------
torch.manual_seed(1337)

# -----------------------------------------------------------------------------
# 1. HYPERPARAMETERS
# These control model size and training. The defaults train in ~1-3 min on a
# laptop CPU. Bigger numbers = smarter model but slower. Try changing them once
# the whole thing works — that experimentation IS the learning.
# -----------------------------------------------------------------------------
batch_size   = 32     # how many independent text chunks we process at once
block_size   = 64     # context length: how many characters the model sees to predict the next one
max_iters     = 3000  # total training steps
eval_interval = 300   # how often to print train/val loss
eval_iters    = 100   # how many batches to average when measuring loss
learning_rate = 1e-3  # step size for the optimizer
n_embd  = 96          # embedding dimension (the "width" of the model)
n_head  = 4           # number of attention heads (n_embd must be divisible by this)
n_layer = 4           # number of transformer blocks stacked on top of each other
dropout = 0.1         # fraction of activations randomly zeroed during training (regularization)
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- Tokenizer ---------------------------------------------------------------
# "char": one token per character (simplest; great for seeing the mechanics).
# "bpe":  train a small Byte-Pair Encoding tokenizer on the data — subword units,
#         the way real models work. Requires the `tokenizers` library.
tokenizer_type = "char"
bpe_vocab_size = 512      # target vocab size when tokenizer_type == "bpe"

# --- Sampling controls (used at generation time) -----------------------------
# temperature < 1.0 -> more confident/repetitive; > 1.0 -> more random/creative.
# top_k keeps only the k most likely next tokens before sampling (None = off).
sample_temperature = 1.0
sample_top_k = None

# --- Checkpointing -----------------------------------------------------------
# If resume is True and this file exists, we load trained weights and skip
# straight to generation instead of retraining.
checkpoint_path = "model.pt"
resume = False

# --- Modern architecture upgrades (toggle to compare with the classic setup) -
# The classic path (both False) is GPT-2 style: learned absolute position
# embeddings + LayerNorm. Real small models (Llama, Qwen, ...) instead use:
#   use_rope     -> Rotary Position Embeddings: encode position by ROTATING the
#                   query/key vectors instead of adding a learned position vector.
#                   Generalizes better to positions and is parameter-free.
#   use_rmsnorm  -> RMSNorm: a cheaper LayerNorm that only rescales (no mean
#                   subtraction, no bias). Fewer ops, works just as well.
# Flip these and re-train to feel the difference; the classic path stays intact.
use_rope = False
use_rmsnorm = False

# -----------------------------------------------------------------------------
# 2. DATA + TOKENIZER
# A language model just predicts the next token. Here a "token" is a single
# character — the simplest possible tokenizer. No external vocab, no BPE.
#
# We read input.txt if it exists (drop in tinyshakespeare or any .txt to make it
# more interesting), otherwise we fall back to a small built-in sample so the
# script runs with zero setup.
# -----------------------------------------------------------------------------
try:
    with open("input.txt", "r", encoding="utf-8") as f:
        text = f.read()
    print(f"Loaded input.txt ({len(text):,} characters)")
except FileNotFoundError:
    # Tiny built-in corpus so the demo works out of the box. Replace with a real
    # dataset for real results — see the README.
    text = (
        "To be, or not to be, that is the question:\n"
        "Whether 'tis nobler in the mind to suffer\n"
        "The slings and arrows of outrageous fortune,\n"
        "Or to take arms against a sea of troubles\n"
        "And by opposing end them. To die-to sleep,\n"
        "No more; and by a sleep to say we end\n"
        "The heart-ache and the thousand natural shocks\n"
        "That flesh is heir to: 'tis a consummation\n"
        "Devoutly to be wish'd. To die, to sleep;\n"
        "To sleep, perchance to dream-ay, there's the rub:\n"
    ) * 200  # repeat so there's enough data to train on
    print(f"No input.txt found; using built-in sample ({len(text):,} characters)")

# Build a tokenizer: a pair of functions `encode` (text -> list[int]) and
# `decode` (list[int] -> text), plus `vocab_size`. Two interchangeable schemes:
if tokenizer_type == "char":
    # CHARACTER-LEVEL: the vocabulary is just the unique characters in the text.
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}   # string -> int
    itos = {i: ch for i, ch in enumerate(chars)}   # int -> string
    encode = lambda s: [stoi[c] for c in s]                 # "hi" -> [40, 41]
    decode = lambda l: "".join(itos[i] for i in l)          # [40, 41] -> "hi"
    print(f"Tokenizer: char-level, vocab = {vocab_size}")

elif tokenizer_type == "bpe":
    # BYTE-PAIR ENCODING: start from raw bytes, then repeatedly merge the most
    # frequent adjacent pair into a new token. This yields subword units (common
    # words become single tokens, rare words split into pieces) — exactly how
    # GPT-2/Llama/etc. tokenize. We train a fresh BPE on THIS text so the vocab
    # stays small. (Deterministic given the same text + vocab size, which is why
    # we can rebuild it on resume without saving it.)
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder

    _tok = Tokenizer(BPE(unk_token=None))
    _tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    _tok.decoder = ByteLevelDecoder()
    _trainer = BpeTrainer(
        vocab_size=bpe_vocab_size,
        show_progress=False,
        initial_alphabet=ByteLevel.alphabet(),  # every byte is representable -> lossless round-trip
    )
    _tok.train_from_iterator([text], _trainer)
    vocab_size = _tok.get_vocab_size()
    encode = lambda s: _tok.encode(s).ids
    decode = lambda l: _tok.decode(l)
    print(f"Tokenizer: BPE, vocab = {vocab_size} (target {bpe_vocab_size})")

else:
    raise ValueError(f"Unknown tokenizer_type: {tokenizer_type!r}")

# Encode the entire dataset into one long tensor of token ids, then split
# 90% for training and 10% for validation (to detect overfitting).
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(split):
    """Grab a random batch of (input, target) pairs.

    For each chunk of `block_size` characters (x), the target (y) is the SAME
    chunk shifted one character to the right — i.e. "what comes next" at every
    position. That single idea is the entire training objective.
    """
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))          # random start indices
    x = torch.stack([d[i:i + block_size] for i in ix])              # (B, T) inputs
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])      # (B, T) targets (shifted by 1)
    return x.to(device), y.to(device)


# -----------------------------------------------------------------------------
# 3. THE MODEL
# A decoder-only Transformer, built bottom-up: Head -> MultiHead -> FeedForward
# -> Block -> GPT.
# -----------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Root-Mean-Square LayerNorm (used by Llama et al.).

    Plain LayerNorm subtracts the mean and divides by the std, then scales and
    shifts. RMSNorm skips the mean-centering and the bias: it just divides by
    the root-mean-square of the vector and rescales. Cheaper, and empirically
    just as good.
    """

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))   # learned per-feature scale

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * (x * rms)


def make_norm(dim):
    """Pick the normalization layer based on the config flag."""
    return RMSNorm(dim) if use_rmsnorm else nn.LayerNorm(dim)


def build_rope_cache(seq_len, head_dim, base=10000):
    """Precompute the cos/sin tables RoPE rotates query/key vectors by.

    RoPE assigns each position a rotation angle that grows with position and
    differs per dimension-pair. Rotating Q and K by these angles makes their dot
    product depend on their RELATIVE distance — that's how position gets encoded
    without any learned position embedding. Returns cos/sin of shape (T, dim/2).
    """
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(seq_len).float()
    freqs = torch.outer(pos, theta)          # (T, head_dim/2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin):
    """Rotate the (x1, x2) dimension-pairs of x by the precomputed angles.

    x: (B, T, head_dim). We split into even/odd dims, apply a 2D rotation to
    each pair, then interleave back.
    """
    T = x.shape[1]
    cos, sin = cos[:T], sin[:T]              # (T, head_dim/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]      # each (B, T, head_dim/2)
    xr1 = x1 * cos - x2 * sin
    xr2 = x1 * sin + x2 * cos
    return torch.stack((xr1, xr2), dim=-1).flatten(-2)  # interleave -> (B, T, head_dim)


class Head(nn.Module):
    """One head of self-attention.

    Self-attention lets each position look at earlier positions and pull in
    information from them. Each token emits a query ("what am I looking for?"),
    a key ("what do I contain?"), and a value ("what will I share if attended
    to?"). Attention = softmax(Q·Kᵀ) · V, with future positions masked out so a
    token can't cheat by looking ahead.
    """

    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # A lower-triangular matrix used as a mask. Registered as a buffer (not a
        # parameter) because it's fixed, not learned.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
        if use_rope:
            # Precompute rotation tables for this head size (buffers move with .to(device)).
            cos, sin = build_rope_cache(block_size, head_size)
            self.register_buffer("rope_cos", cos)
            self.register_buffer("rope_sin", sin)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)     # (B, T, head_size)
        q = self.query(x)   # (B, T, head_size)
        if use_rope:
            # Encode position by rotating queries and keys (no position embedding needed).
            q = apply_rope(q, self.rope_cos, self.rope_sin)
            k = apply_rope(k, self.rope_cos, self.rope_sin)
        # Attention scores ("affinities"): how much each query matches each key.
        # Scale by 1/sqrt(head_size) to keep the softmax from saturating.
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5          # (B, T, T)
        # Causal mask: position t may only attend to positions <= t.
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)                                 # turn scores into weights that sum to 1
        wei = self.dropout(wei)
        v = self.value(x)                                            # (B, T, head_size)
        return wei @ v                                               # weighted sum of values -> (B, T, head_size)


class MultiHeadAttention(nn.Module):
    """Several attention heads running in parallel, then concatenated.

    Different heads can specialize (one tracks the previous character, another
    tracks matching brackets, etc.). We concatenate their outputs and project
    back to n_embd.
    """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)         # (B, T, n_embd)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """A simple per-position MLP. After tokens have communicated via attention,
    this lets each position 'think' on the gathered information independently.
    The 4x expansion (n_embd -> 4*n_embd -> n_embd) is a Transformer convention.
    """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One Transformer block: communication (attention) then computation (MLP).

    Two key tricks make deep networks trainable:
      - Residual connections (x = x + sublayer(x)): gradients flow straight
        through the '+', so stacking many blocks stays stable.
      - LayerNorm before each sublayer (the 'pre-norm' arrangement used by GPT-2+).
    """

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1  = make_norm(n_embd)
        self.ln2  = make_norm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # attention sublayer + residual
        x = x + self.ffwd(self.ln2(x))   # feed-forward sublayer + residual
        return x


class GPT(nn.Module):
    """The full model: embeddings -> N transformer blocks -> final linear head."""

    def __init__(self):
        super().__init__()
        # Each token id maps to a learned vector...
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)
        # ...and (classic path only) each POSITION also gets a learned vector so
        # the model knows word order. With RoPE, position is injected inside
        # attention instead, so we don't need this table at all.
        if not use_rope:
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = make_norm(n_embd)                    # final normalization
        self.lm_head = nn.Linear(n_embd, vocab_size)     # projects to per-character scores (logits)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                          # (B, T, n_embd)
        if use_rope:
            x = tok_emb              # position is added inside each attention head via RoPE
        else:
            pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T, n_embd)
            x = tok_emb + pos_emb    # inject position info into token vectors
        x = self.blocks(x)           # run through the transformer stack
        x = self.ln_f(x)
        logits = self.lm_head(x)     # (B, T, vocab_size) — a score for each possible next char

        if targets is None:
            loss = None
        else:
            # Cross-entropy compares predicted next-char distribution to the true
            # next char. PyTorch wants (N, vocab) and (N,), so we flatten B and T.
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Autoregressive sampling: predict one token, append it, repeat.

        temperature scales the logits before softmax: <1 sharpens the
        distribution (safer, more repetitive), >1 flattens it (more surprising).
        top_k restricts sampling to the k highest-scoring tokens, cutting off the
        long tail of unlikely (often garbage) options.
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]          # never feed more than block_size of context
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # we only care about the LAST position's prediction
            if top_k is not None:
                # Keep the top_k logits; set the rest to -inf so softmax zeros them.
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)        # convert scores to probabilities
            idx_next = torch.multinomial(probs, num_samples=1)  # sample (not argmax) -> variety
            idx = torch.cat((idx, idx_next), dim=1)  # append and continue
        return idx


# -----------------------------------------------------------------------------
# 4. TRAINING
# -----------------------------------------------------------------------------
@torch.no_grad()
def estimate_loss():
    """Average loss over several batches for a stable readout (train + val)."""
    out = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# Everything below runs only when you execute `python gpt.py` directly. Guarding
# it means other scripts (e.g. prompt.py) can `import gpt` to reuse the GPT class,
# tokenizer, and config WITHOUT kicking off training.
if __name__ == "__main__":
    model = GPT().to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    if resume and os.path.exists(checkpoint_path):
        # Load previously trained weights and skip training entirely.
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Loaded weights from {checkpoint_path}; skipping training.")
    else:
        # AdamW is the standard optimizer for Transformers.
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

        print(f"\nTraining on {device} ...")
        for it in range(max_iters):
            # Periodically report how we're doing. If val loss climbs while train
            # loss keeps dropping, the model is overfitting.
            if it % eval_interval == 0 or it == max_iters - 1:
                losses = estimate_loss()
                print(f"step {it:5d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

            xb, yb = get_batch("train")
            logits, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)  # clear old gradients
            loss.backward()                        # backpropagation: compute gradients
            optimizer.step()                       # nudge weights to reduce loss

        # Save the trained weights so a future run with resume=True can skip training.
        # NOTE: on resume the tokenizer is rebuilt from the same data, so keep the
        # same input.txt and tokenizer_type or the vocab (and these weights) won't match.
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Saved weights to {checkpoint_path}")

    # -------------------------------------------------------------------------
    # 5. GENERATE A DEMO SAMPLE
    # Start from a single newline character and let the model dream up text.
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("GENERATED SAMPLE")
    print("=" * 60)
    context = torch.zeros((1, 1), dtype=torch.long, device=device)  # start token
    out = model.generate(
        context,
        max_new_tokens=500,
        temperature=sample_temperature,
        top_k=sample_top_k,
    )
    print(decode(out[0].tolist()))
