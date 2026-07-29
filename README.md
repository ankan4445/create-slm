# create-slm — a char-level GPT from scratch

A tiny, single-file, decoder-only Transformer (the GPT family, shrunk down) built
for **learning the internals**. Read [gpt.py](gpt.py) top to bottom — every part is
commented — then train it and watch it generate text.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python gpt.py
```

It trains for ~1-3 minutes on CPU, prints the loss dropping, then prints a
500-character sample the model invented. With the built-in mini-dataset the
output won't be meaningful — that's expected. The point is to see the full
pipeline work end to end.

## Make it interesting

Drop a real text file named `input.txt` in this folder and rerun. A classic
choice is **tinyshakespeare** (~1 MB of Shakespeare). Any plain-text file works —
your own writing, code, song lyrics. More/cleaner data = better output.

## The mental model

```
characters -> integer tokens -> token+position embeddings
   -> [ self-attention -> feed-forward ] x n_layer   (the Transformer blocks)
   -> logits (a score per possible next character)
   -> cross-entropy loss during training
   -> sampling loop during generation
```

## Chat with a trained model

After `python gpt.py` has saved a `model.pt`, continue text you type:

```powershell
python prompt.py "To be, or not"    # one-shot continuation
python prompt.py                     # interactive loop (Ctrl-C to quit)
```

[prompt.py](prompt.py) imports [gpt.py](gpt.py) to reuse the model and
tokenizer — no retraining. (That works because gpt.py guards its training under
`if __name__ == "__main__":`.)

## Config knobs (top of `gpt.py`)

All toggled from the config block near the top of the file:

- **Tokenizer** — `tokenizer_type = "char"` (default) or `"bpe"`. BPE trains a
  small subword vocabulary on your text (`bpe_vocab_size`), the way real models
  work. This is the single biggest step toward how GPT-2/Llama tokenize.
- **Sampling** — `sample_temperature` (<1 safer/repetitive, >1 more creative)
  and `sample_top_k` (keep only the k likeliest next tokens; `None` = off).
- **Checkpoints** — training saves weights to `checkpoint_path` (`model.pt`).
  Set `resume = True` to load them and skip straight to generation. Keep the
  same `input.txt` and `tokenizer_type` on resume, or the vocab won't match.
- **Modern architecture** — `use_rope` swaps learned absolute position
  embeddings for Rotary Position Embeddings (rotates Q/K by position);
  `use_rmsnorm` swaps LayerNorm for the cheaper RMSNorm. Both are what Llama-era
  models use. Flip them, re-train, and diff the code against the classic path.

## What to try next (in rough order)

1. **Change hyperparameters** — `n_layer`, `n_embd`, `block_size`,
   `learning_rate`. Watch how loss and sample quality change.
2. **Feed bigger/cleaner data** via `input.txt`.
3. **Flip `tokenizer_type` to `"bpe"`** and compare against char-level.
4. **Play with `sample_temperature` / `sample_top_k`** to feel how they shape
   the output.
5. **Flip `use_rope` / `use_rmsnorm`** and compare against the classic GPT-2
   path. Then try implementing the one remaining modern staple yourself —
   **SwiGLU** in the feed-forward layer.

## Where this maps to real models

This *is* the GPT-2 architecture, just small. Production small models (SmolLM,
Phi, Qwen, Llama) add: BPE tokenizers, RoPE positional encoding, RMSNorm,
SwiGLU activations, far more data, and much more compute. The core loop —
next-token prediction with a masked decoder Transformer — is identical.
