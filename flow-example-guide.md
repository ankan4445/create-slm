# The full flow, by example: from your input to generated Bengali

This guide traces **one real example** all the way through the small language model in
[gpt.py](gpt.py) — from the moment you type a prompt to the characters it generates back.

The model here is a tiny **decoder-only, character-level GPT** (the same architecture family
as GPT-2 or Llama, shrunk to fit one readable file). It is a *base completion* model: the only
thing it was ever trained to do is **predict the next character**. It has no chat interface, no
"assistant," and — importantly — **no system prompt**. We'll trace what it actually does, and
then, in the final section, see how real chat models build a system prompt on top of exactly
this machinery.

Every number, shape, token id, and probability below comes from a real run of this exact code:
[gpt.py](gpt.py) trained on [input.txt](input.txt) (a small Bengali learning phrasebook), traced
on the prompt `"আমি বাংলা "`. The generated text and the translations in the corpus are
illustrative for learning — review any model output before using it in customer-facing material.

## Contents

1. [The big picture (and what a "system prompt" really is here)](#1-the-big-picture-and-what-a-system-prompt-really-is-here)
2. [From text to token IDs (the tokenizer)](#2-from-text-to-token-ids-the-tokenizer)
3. [Token IDs become vectors (embeddings)](#3-token-ids-become-vectors-embeddings)
4. [The transformer blocks (attention + feed-forward)](#4-the-transformer-blocks-attention--feed-forward)
5. [From vectors to a next character (logits, training vs. inference)](#5-from-vectors-to-a-next-character-logits-training-vs-inference)
6. [End to end — and how real chat models add a system prompt](#6-end-to-end--and-how-real-chat-models-add-a-system-prompt)

---

## 1. The big picture (and what a "system prompt" really is here)

This tutorial builds one small thing all the way down: a **decoder-only, character-level GPT** — the same architecture family as GPT-2 or Llama, shrunk until it fits in a single readable file, [gpt.py](gpt.py). It is a *language model* in the most literal sense: its only skill, the only thing it was ever trained to do, is **predict the next character** given the characters so far.

A few facts pin down exactly how tiny "tiny" is. The whole model is defined by the hyperparameters at the top of [gpt.py](gpt.py):

| Setting | Value | Meaning |
|---|---|---|
| `vocab_size` | **89** | number of distinct characters the model knows (built from the training text) |
| `block_size` | 64 | context length — how many characters it can look back at |
| `n_embd` | 96 | width of each token's vector |
| `n_head` | 4 | attention heads per block |
| `n_layer` | 4 | number of stacked transformer blocks (the "N" below) |

The "vocabulary" isn't a word list — it's literally the 89 unique characters found in the training text, sorted. The tokenizer is just two dictionaries built in [gpt.py](gpt.py): `stoi` (char → int) and `itos` (int → char), wrapped by `encode` and `decode`. That's it. `encode("hi")` might give `[40, 41]`; `decode([40, 41])` gives back `"hi"`.

### The end-to-end pipeline

During training, `get_batch` hands the model chunks of shape `(B, T)` = `(32, 64)` and their one-character-shifted targets, and `GPT.forward` turns them into `logits` of shape `(B, T, 89)` — a next-character score for every position. At *generation* time we run the same forward pass in a loop, feeding the model its own output. That loop lives in `GPT.generate`:

```
  prompt string
     │   encode()          char → int, via stoi
     ▼
  token ids  idx : (1, T)
     │   token_embedding_table  +  position_embedding_table
     ▼
  x : (1, T, 96)
     │   blocks  —  N = 4 × Block  (self-attention, then MLP)
     ▼
  x : (1, T, 96)
     │   ln_f  →  lm_head
     ▼
  logits : (1, T, 89)  ──keep last position──▶  logits[:, -1, :] : (1, 89)
                                                     │  / temperature, softmax
                                                     ▼
                                                 probs : (1, 89)
                                                     │  multinomial sample
                                                     ▼
                                                 next id ──┐
     ▲──────────────────────── loop ────────────────────── ┘  append to idx
     │
  decode(idx)  →  text
```

Two details worth noticing now. First, position is injected by *adding* a learned position vector to each token vector (`tok_emb + pos_emb` in `GPT.forward`) — that's the classic GPT-2 arrangement this file uses by default. Second, `generate` samples with `torch.multinomial` rather than always taking the top score, which is why the same prompt can produce different continuations.

### What "your input" actually is here — and what a "system prompt" is not

This is the conceptual point to carry through the whole tutorial:

> **This model is a *base completion* model. It has no system prompt and no user/assistant roles.**

There is nowhere in [gpt.py](gpt.py) that defines "the assistant," "the user," or "instructions." The model does exactly one thing: given a prefix of characters, guess what characters come next. When you run [prompt.py](prompt.py), *your input is simply the prefix string* you pass in — nothing more. `encode_prompt` turns your text into token ids (dropping any character not among the 89 it knows — and printing a notice when it does — and falling back to token `0` if the prompt is empty), and `continue_text` feeds those ids straight into `GPT.generate` as the starting `idx`. You are not "talking to" the model; you are handing it the opening of a document and asking it to keep typing.

```bash
python prompt.py "To be, or not"   # the model just continues this string
```

So the roles you're used to from ChatGPT-style tools — a hidden **system prompt** ("You are a helpful assistant…"), a **user** turn, an **assistant** turn — are *not present in this model at all*. They are not a property of transformers or of next-token prediction. They are a convention layered on **later**, during a separate *chat fine-tuning* stage, where a model is trained on conversations formatted with special role markers. Our model never saw any of that; it only ever saw raw text and learned to continue it.

We'll return to this in the final section, which shows concretely how a real chat model wraps your message in a system prompt and role structure — turning a bare completion engine like this one into something that appears to follow instructions.

---

## 2. From text to token IDs (the tokenizer)

A neural network can't read text — it does arithmetic on numbers. So the very first job is to turn characters into integers (and back again). That translation layer is the **tokenizer**, and it's the first thing [gpt.py](gpt.py) builds after loading the data.

### The corpus

The training text lives in [input.txt](input.txt): a small Bengali learning phrasebook — greetings, common phrases, and their romanized readings — totalling **1,422 characters**. [gpt.py](gpt.py) reads it with:

```python
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()
```

Everything the model will ever know about language comes from these 1,422 characters. A tiny corpus keeps training fast and, more importantly, keeps the vocabulary small enough to inspect by hand.

### Building the vocabulary

With `tokenizer_type = "char"` (the default), the tokenizer is *character-level*: every distinct character becomes one token. Building it is four lines in [gpt.py](gpt.py):

```python
chars = sorted(list(set(text)))          # every unique character, in codepoint order
vocab_size = len(chars)                  # -> 89
stoi = {ch: i for i, ch in enumerate(chars)}   # string -> int
itos = {i: ch for i, ch in enumerate(chars)}   # int -> string
```

`set(text)` throws away duplicates, `sorted(...)` puts the survivors in a fixed order, and `enumerate` hands each one an integer id. For this corpus that yields **`vocab_size = 89`**. Those 89 tokens break down as:

| Category | Count | Examples |
|---|---|---|
| Bengali characters | 37 | আ, ম, ি, া, ং, ল … |
| Latin letters | 38 | the romanizations, e.g. `nomoshkar` |
| Punctuation / symbols | 12 | `-`, `(`, `)`, `=` … |
| Space | 1 | `U+0020` → id `1` |
| Newline | 1 | `U+000A` → id `0` |

Because the list is sorted by Unicode codepoint, newline (`U+000A`) gets id `0` and space (`U+0020`) gets id `1` — they sort ahead of every letter.

### stoi, itos, and the encode/decode lambdas

`stoi` ("string to int") and `itos` ("int to string") are just the two lookup directions of the same table. The `encode`/`decode` functions wrap them:

```python
encode = lambda s: [stoi[c] for c in s]          # text  -> list[int]
decode = lambda l: "".join(itos[i] for i in l)   # list[int] -> text
```

`encode` walks a string character by character, replacing each with its id. `decode` does the reverse and joins the characters back into a string. They are exact inverses, so `decode(encode(s)) == s` for any text built from the 89 known characters.

### Walking a real example

Take the prompt **`"আমি বাংলা "`** ("I ... Bengali", with a trailing space). Feeding it through `encode` gives:

```python
encode("আমি বাংলা ")  ->  [56, 75, 84, 1, 73, 83, 53, 78, 83, 1]
```

Ten characters in, ten ids out — a strict one-to-one mapping. Here is every character with its id and Unicode codepoint:

| Char | ID | Codepoint | Unicode name |
|---|---|---|---|
| আ | 56 | U+0986 | BENGALI LETTER AA |
| ম | 75 | U+09AE | BENGALI LETTER MA |
| ি | 84 | U+09BF | BENGALI VOWEL SIGN I |
| (space) | 1 | U+0020 | SPACE |
| ব | 73 | U+09AC | BENGALI LETTER BA |
| া | 83 | U+09BE | BENGALI VOWEL SIGN AA |
| ং | 53 | U+0982 | BENGALI SIGN ANUSVARA |
| ল | 78 | U+09B2 | BENGALI LETTER LA |
| া | 83 | U+09BE | BENGALI VOWEL SIGN AA |
| (space) | 1 | U+0020 | SPACE |

Notice the id `83` appears twice (both `া`) and id `1` appears twice (both spaces): the *same character always gets the same id*, no matter where it sits.

### The key point: one token per Unicode codepoint

This is where Bengali makes the mechanics vivid. To a human reader, `"আমি"` looks like two written syllables and `"বাংলা"` like two more. But the tokenizer doesn't see syllables or glyphs — it sees **Unicode codepoints**, and Bengali builds syllables by *combining* a consonant with separate vowel-sign and diacritic codepoints:

- **`আমি` → 3 tokens** `[56, 75, 84]`. The `ি` (`U+09BF`, vowel sign I) is its own codepoint that visually attaches to `ম`, but to the tokenizer it's a standalone token.
- **`বাংলা` → 5 tokens** `[73, 83, 53, 78, 83]`. Here the combining marks stack up: the matra `া` (`U+09BE`), the anusvara `ং` (`U+0982`), and a second `া` are each separate tokens.

So the model never sees a whole syllable like `মি` or `বাং`. It sees a stream of **sub-glyph pieces** — base letters, vowel signs (matras), and the anusvara — and has to learn, purely from statistics, which pieces tend to follow which. That's harder than it looks: rendering `মি` as one glyph is the display layer's job, not the model's.

### Why this matters downstream

These ids are the model's entire input alphabet. [gpt.py](gpt.py) encodes the whole corpus into one long tensor and slices training examples from it in `get_batch`:

```python
data = torch.tensor(encode(text), dtype=torch.long)   # every char -> its id
...
def get_batch(split):
    ...
    x = torch.stack([d[i:i + block_size] for i in ix])          # (B, T) inputs
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])  # (B, T) targets (shifted by 1)
```

`get_batch` grabs a window of ids as the input `x` and the *same window shifted one position right* as the target `y`. In other words, at every position the model is trained to predict the next token id — and with a char tokenizer, "next token" means "next codepoint," matras and anusvara included.

### The alternative: BPE

Character-level is the simplest scheme and the best one for *seeing* how everything works, but it's not how production models tokenize. Setting `tokenizer_type = "bpe"` in [gpt.py](gpt.py) switches to **Byte-Pair Encoding**: instead of a fixed alphabet of characters, BPE starts from raw bytes and repeatedly merges the most frequent adjacent pair into a new token, growing toward a target `bpe_vocab_size = 512`. Common sequences collapse into single tokens, so a whole matra-plus-consonant cluster could become one token instead of two or three. That means shorter id sequences and more context per step — at the cost of a vocabulary you can no longer read off by hand. For learning the mechanics, char-level's one-token-per-codepoint transparency is exactly what we want, so the rest of this tutorial stays on `"char"`.

---

## 3. Token IDs become vectors (embeddings)

The tokenizer handed us a list of integer ids, but integers carry no meaning a network can work with — id `41` isn't "one more than" id `40` in any useful sense. The first thing the model does is turn each id into a learned vector of numbers that training is free to shape. This happens in two lookup tables, both created in `GPT.__init__` and used in `GPT.forward` ([gpt.py](gpt.py)).

### Two lookup tables

```python
self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)   # 89 x 96
self.position_embedding_table = nn.Embedding(block_size, n_embd)   # 64 x 96
```

An `nn.Embedding` is just a table of rows you index into. Each row is a vector of length `n_embd = 96` (the "width" of the model), and every value in it is a learned parameter.

| Table | Shape | One row per... | Rows |
|---|---|---|---|
| `token_embedding_table` | 89 x 96 | vocabulary token | 89 (one per unique character) |
| `position_embedding_table` | 64 x 96 | slot in the context | 64 (`block_size`, the max context length) |

The position table only exists on the classic path. In `GPT.__init__` it is created inside `if not use_rope:` — with RoPE turned on there is no position table at all (more on that below).

### The two lookups, then an add

Here is the relevant slice of `GPT.forward` for our running example, where we feed in one sequence of 10 token ids:

```python
B, T = idx.shape                                   # B = 1, T = 10
tok_emb = self.token_embedding_table(idx)          # (1, 10, 96)
pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (10, 96)
x = tok_emb + pos_emb                              # (1, 10, 96)
```

- `tok_emb` looks up the 96-dim vector for each of the 10 tokens, giving shape **(1, 10, 96)**.
- `pos_emb` looks up a vector for each position `0, 1, ..., 9`, giving shape **(10, 96)** — one vector per slot, independent of which token sits there.
- Adding them broadcasts the `(10, 96)` position vectors across the batch, producing `x` of shape **(1, 10, 96)**. Position 3's token vector always gets position 3's vector added, position 4's always gets position 4's, and so on.

From here on, `x` is the running representation that flows through the whole network.

### The (B, T, C) convention

Almost every tensor in this model has three axes, and the code names them `B, T, C`:

| Axis | Name | Here | Meaning |
|---|---|---|---|
| B | batch | 1 | how many independent sequences we process at once |
| T | time | 10 | how many tokens in the sequence (positions in time) |
| C | channels | 96 | features per token — the `n_embd` numbers describing it |

So `x` of shape `(1, 10, 96)` reads as: *one sequence, ten tokens, each described by ninety-six numbers.* Keeping this convention in mind makes the rest of the model easy to follow — attention shuffles information along the **T** axis, and the feed-forward layers transform the **C** axis.

### Why positions are needed at all

Self-attention — the mechanism in `Head.forward` — computes how much each token should attend to every other token purely from their content. It has no built-in notion of order: if you shuffled the tokens, attention would happily produce the same set of relationships. That means "dog bites man" and "man bites dog" would look identical to it.

Language obviously depends on order, so we have to inject position information ourselves. The classic fix, used here, is the simplest one that works: give every slot its own learned vector and add it to the token's vector. Now position 0 and position 5 start out looking different even if they hold the same character, and attention can learn to use that.

### The `use_rope` toggle

The config flag `use_rope` (in the HYPERPARAMETERS section of [gpt.py](gpt.py)) swaps this approach out entirely. When it is `True`:

- `GPT.__init__` never creates `position_embedding_table`.
- `GPT.forward` skips the add and sets `x = tok_emb` directly.
- Position is instead encoded *inside* each attention head by **rotating** the query and key vectors according to their position (see `build_rope_cache` and `apply_rope` in [gpt.py](gpt.py)).

Rotary position embeddings are what modern small models like Llama and Qwen use: they add no parameters and make attention depend on the *relative* distance between tokens rather than absolute slots. For this tutorial `use_rope = False`, so we stay on the classic learned-position path described above.

---

## 4. The transformer blocks (attention + feed-forward)

Now `x` of shape `(1, 10, 96)` flows through the stack of `n_layer = 4` identical **blocks**. Each block does two things, and each is wrapped in a residual connection. From `Block.forward` in [gpt.py](gpt.py):

```python
x = x + self.sa(self.ln1(x))     # 1) communicate: normalize, then self-attention
x = x + self.ffwd(self.ln2(x))   # 2) compute:     normalize, then feed-forward
```

The pattern is **normalize → sublayer → add back**. Normalizing *before* the sublayer (the "pre-norm" arrangement) and adding the result back onto `x` (the residual `x + ...`) is what keeps a deep stack trainable: gradients flow straight through the `+`, and each block only has to learn a small *adjustment* to the running representation rather than rebuild it.

### Self-attention: query, key, value

Attention is where tokens look at each other. Each attention head (`Head` in [gpt.py](gpt.py)) projects every token vector into three smaller vectors of size `head_size = 24` via three bias-free linear layers:

- **query** — "what am I looking for?"
- **key** — "what do I contain?"
- **value** — "what will I hand over if attended to?"

A token's query is compared against every token's key by a dot product; the results, scaled and softmax-ed, become attention weights that mix the values together. From `Head.forward`:

```python
k = self.key(x)        # (B, T, 24)
q = self.query(x)      # (B, T, 24)
wei = q @ k.transpose(-2, -1) * head_size**-0.5      # (B, T, T) affinity scores
wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))   # causal mask
wei = F.softmax(wei, dim=-1)                          # each row sums to 1
out = wei @ self.value(x)                             # weighted mix of values
```

Two details matter. The `* head_size**-0.5` scaling (dividing by √24) keeps the dot products from growing large and saturating the softmax. And the **causal mask** — `self.tril` is a lower-triangular matrix of ones — sets every "future" position to `-inf` before the softmax, so position *t* can attend only to positions `≤ t`. That is what makes this a *decoder*: when predicting the next character, a token is never allowed to peek ahead.

### The real attention pattern

Here is the actual attention matrix `wei` for **layer 0, head 0**, computed on our prompt `"আমি বাংলা "` after training. Row *i* shows how position *i* distributes its attention over positions `0..i` (each row sums to 1; the upper triangle is zero because of the mask):

| from ↓ \ to → | 0 আ | 1 ম | 2 ি | 3 ␠ | 4 ব | 5 া | 6 ং | 7 ল | 8 া | 9 ␠ |
|---|---|---|---|---|---|---|---|---|---|---|
| **0 আ** | **1.000** | · | · | · | · | · | · | · | · | · |
| **1 ম** | **0.711** | 0.289 | · | · | · | · | · | · | · | · |
| **2 ি** | **0.692** | 0.112 | 0.196 | · | · | · | · | · | · | · |
| **3 ␠** | 0.136 | **0.650** | 0.109 | 0.105 | · | · | · | · | · | · |
| **4 ব** | 0.216 | **0.292** | 0.113 | 0.183 | 0.196 | · | · | · | · | · |
| **5 া** | 0.095 | 0.078 | 0.235 | **0.268** | **0.268** | 0.056 | · | · | · | · |
| **6 ং** | 0.081 | 0.029 | 0.109 | 0.029 | 0.198 | **0.442** | 0.110 | · | · | · |
| **7 ল** | 0.067 | 0.112 | 0.154 | 0.065 | **0.254** | 0.087 | 0.231 | 0.031 | · | · |
| **8 া** | 0.121 | 0.075 | 0.140 | 0.053 | 0.094 | 0.078 | 0.050 | **0.303** | 0.086 | · |
| **9 ␠** | 0.083 | **0.174** | 0.037 | 0.077 | 0.170 | 0.022 | 0.067 | 0.133 | 0.089 | 0.147 |

Reading a few rows makes attention concrete:

- **Position 0 (`আ`)** has nothing to look back at, so it attends 100% to itself (`1.000`).
- **Position 1 (`ম`)** puts most of its weight (`0.711`) on the opening `আ` — the character that precedes it.
- **Position 6 (`ং`, the anusvara)** attends most strongly (`0.442`) to position 5 (`া`), the matra right before it — the model has learned that these combining marks cluster together.
- **Position 7 (`ল`)** leans on position 4 (`ব`, `0.254`), and **position 8 (`া`)** leans on position 7 (`ল`, `0.303`) — it is stitching together the pieces of `বাংলা`.

This is just one of the `n_head × n_layer = 4 × 4 = 16` attention patterns in the model; different heads and layers specialize in different relationships.

### Multiple heads, then the feed-forward

`MultiHeadAttention` runs `n_head = 4` such heads in parallel (each `head_size = 24`), concatenates their outputs back to `4 × 24 = 96 = n_embd`, and projects once more. Running several heads lets the model track several kinds of relationship at once.

After tokens have exchanged information via attention, the second sublayer lets each position *think* about what it gathered. `FeedForward` is a per-position MLP that expands the width by 4× and back:

```python
nn.Linear(n_embd, 4 * n_embd),   # 96 -> 384
nn.ReLU(),
nn.Linear(4 * n_embd, n_embd),   # 384 -> 96
```

It is applied independently to every position (it never mixes tokens — that's attention's job). Attention moves information *across* the T axis; the feed-forward transforms it *within* the C axis. Four blocks of (attention + feed-forward) later, `x` is still shape `(1, 10, 96)`, but each vector now encodes rich context about everything that came before it.

---

## 5. From vectors to a next character (logits, training vs. inference)

After the last Transformer block, every position holds a 96-dimensional vector (`n_embd = 96`) that has absorbed context from all earlier characters. Two small steps turn that into a concrete prediction, in [gpt.py](gpt.py) `GPT.forward`:

```python
x = self.ln_f(x)             # final normalization (LayerNorm / RMSNorm)
logits = self.lm_head(x)     # nn.Linear(96 -> vocab_size)
```

`ln_f` normalizes the vectors one last time, then `lm_head` is a single linear layer that projects each 96-dim vector to `vocab_size` numbers — one **score (logit) per possible next character**. For our Bangla prompt `"আমি বাংলা "` (1 sequence of 10 characters, vocab of 89), that gives:

| tensor | shape | meaning |
|---|---|---|
| block output | (1, 10, 96) | one 96-d vector per position |
| logits | **(1, 10, 89)** | 89 next-char scores at every one of the 10 positions |

The exact same forward pass feeds both training and generation. What differs is a single `if`: whether you passed `targets`.

### Training (targets provided)

`get_batch` builds inputs `x` and targets `y` where `y` is simply `x` shifted one character to the right — "what comes next" at every position:

```python
x = torch.stack([d[i:i + block_size] for i in ix])              # (B, T)
y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])      # (B, T), shifted by 1
```

That shift-by-one is the entire learning objective. In the `else` branch of `GPT.forward`, cross-entropy compares the predicted distribution at *every* position to the true next character:

```python
if targets is None:
    loss = None
else:
    B, T, C = logits.shape
    loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
```

`cross_entropy` wants a flat `(N, vocab)` table of scores and a flat `(N,)` list of correct answers, so `B` and `T` are collapsed together — a `(B, T, 89)` logits tensor becomes `(B·T, 89)`, scored against `B·T` targets at once. The training loop then does the standard three steps per iteration:

```python
optimizer.zero_grad(set_to_none=True)
loss.backward()      # backprop: gradients for every weight
optimizer.step()     # AdamW nudges weights to lower the loss
```

The script trains for **`max_iters` = 3000** steps with `AdamW` at `learning_rate = 1e-3`, printing train/val loss every `eval_interval = 300` steps; the per-batch loss drops steadily as the model learns the shift-by-one prediction. In the traced run used for this guide, the batch loss fell to about **0.08** — the model has essentially memorized this tiny corpus, which is exactly why the prediction below is so sharp.

### Inference (generate())

At generation time there are no targets, so `loss` is `None` and only the logits matter. `GPT.generate` cares about just the **last** position — the model's guess for the character that comes *after* the prompt:

```python
logits = logits[:, -1, :] / temperature   # keep only the last row -> (1, 89)
if top_k is not None:
    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
    logits[logits < v[:, [-1]]] = float("-inf")
probs = F.softmax(logits, dim=-1)          # scores -> probabilities
idx_next = torch.multinomial(probs, num_samples=1)   # SAMPLE, not argmax
```

Step by step: slice off the last position's 89 scores, divide by `temperature`, optionally keep only the `top_k` highest, `softmax` into a probability distribution, then `multinomial` **draws** one character. Sampling — not `argmax` — is what lets the model vary its output instead of repeating one deterministic path.

For `"আমি বাংলা "` the distribution is almost a spike:

| rank | next char | probability |
|---|---|---|
| 1 | শ | **0.9999** |

The model is so confident that শ (`U+09B6`, the start of শিখছি, "learning") follows that even random sampling picks it virtually every time — `multinomial` and `argmax` would agree here, but on flatter distributions they diverge.

### The autoregressive loop

`GPT.generate` wraps that prediction in a loop that grows the text one character at a time:

```python
for _ in range(max_new_tokens):
    idx_cond = idx[:, -block_size:]   # slide window: never feed more than block_size
    logits, _ = self(idx_cond)
    ...
    idx = torch.cat((idx, idx_next), dim=1)   # append the sampled char, repeat
```

Each pass appends the newly sampled character to the sequence, then re-runs the model on the most recent `block_size = 64` characters (older context slides out of the window). Predict → append → slide → repeat is the whole generation engine.

Two safeguards make inference clean: `GPT.generate` is decorated `@torch.no_grad()` so no gradients are tracked, and calling `model.eval()` (as [prompt.py](prompt.py) does) switches every `nn.Dropout` into pass-through mode, so the same prompt behaves consistently instead of having random activations zeroed out as it does during training.

---

## 6. End to end — and how real chat models add a system prompt

We have now seen every part in isolation. Let's watch them run together on one real prompt, then use that to understand something that trips up almost everyone learning LLMs: what a "system prompt" actually *is*.

### Part A — one full generation, with the real numbers

The entry point is [prompt.py](prompt.py). You type a prefix, it encodes it, and it hands the token ids to `GPT.generate` in [gpt.py](gpt.py). Nothing else. Here is the prompt `"আমি বাংলা "` (note the trailing space — 10 characters) going all the way through.

**Step 1 — text to ids.** `encode_prompt` in [prompt.py](prompt.py) keeps only characters the char-level tokenizer knows (`c in gpt.stoi`), then calls `gpt.encode`. Each Unicode character is one token, so 10 characters become the **10 token ids** `[56, 75, 84, 1, 73, 83, 53, 78, 83, 1]`, shaped into a `(1, 10)` tensor (batch of 1, sequence length 10).

**Step 2 — the forward pass.** `continue_text` calls `model.generate`, whose loop's first act is `logits, _ = self(idx_cond)` — a call to `GPT.forward`. Inside `forward`:

| stage | code in `GPT.forward` | shape |
|---|---|---|
| token embeddings | `token_embedding_table(idx)` | `(1, 10, 96)` |
| + position embeddings | `x = tok_emb + pos_emb` | `(1, 10, 96)` |
| 4 transformer blocks | `x = self.blocks(x)` | `(1, 10, 96)` |
| final norm | `x = self.ln_f(x)` | `(1, 10, 96)` |
| project to vocabulary | `logits = self.lm_head(x)` | `(1, 10, 89)` |

The width `96` is `n_embd`; the `4` blocks come from `n_layer = 4`; the final `89` is `vocab_size` — one score for every distinct character in the training text.

**Step 3 — pick the next token.** The model produced a prediction at *every* one of the 10 positions, but for generation we only want the one that follows the prompt. In `generate`:

```python
logits = logits[:, -1, :] / temperature   # last position only -> (1, 89), here /0.8
v, _ = torch.topk(logits, min(top_k, logits.size(-1)))   # top_k = 10
logits[logits < v[:, [-1]]] = float("-inf")              # discard the rest
probs = F.softmax(logits, dim=-1)          # (1, 89)
idx_next = torch.multinomial(probs, num_samples=1)       # sample, not argmax
idx = torch.cat((idx, idx_next), dim=1)    # append -> (1, 11)
```

With `temperature = 0.8` (sharpening) and `top_k = 10` (keeping only the 10 most likely characters), the distribution collapses hard onto one continuation: **শ** (`U+09B6`) with probability **0.9999**. It is *sampled* rather than argmax-ed, but at that confidence the sample is a formality. The `(1, 10)` context becomes `(1, 11)`.

**Step 4 — repeat.** The loop runs again with the 11 tokens, then 12, and so on for `MAX_NEW_TOKENS` steps. `idx_cond = idx[:, -block_size:]` keeps the context clipped to the last `block_size = 64` tokens. Decoding the final id list back to text (`gpt.decode`) yields the actual recorded run:

```
আমি বাংলা শিখছি (ami bangla shikhchhi) - I am learning Bengali
আমি বুঝতে পারছি না (ami bujhte parchh
```

That is the entire model. There is no separate "understanding" step and no hidden state between calls — every character is produced by re-running `GPT.forward` on the growing text and sampling the last position. **Prediction of the next token, in a loop, is the whole thing.**

### Part B — so where does a "system prompt" come from?

If all a model does is continue text, how does ChatGPT-style behavior — "You are a helpful assistant. User: … Assistant: …" — fit in? The surprising answer: **exactly the same way, with no new machinery.** A chat model is a base model like the one above, taken through two extra training stages:

1. **Supervised fine-tuning (SFT):** keep training next-token prediction, but now on *conversations* instead of raw text.
2. **Preference tuning / RLHF:** further nudge the model toward answers humans rate as better.

Crucially, those conversations are written out as **one flat string** using a *chat template* with special **role tokens**, for example:

```
<|system|>You are a helpful assistant.<|user|>Translate "hello" to Bengali.<|assistant|>নমস্কার
```

At inference the runtime does something almost anticlimactic: it concatenates the system prompt and the user message into that single formatted string, feeds it in, and lets the model **continue after the `<|assistant|>` marker** — the same `generate` loop you just traced. The model stops when it emits an end-of-turn token.

So a system prompt is **not** a privileged control channel. It is just text placed earlier in the context. The model treats it as instructions *only because during SFT it repeatedly saw text after `<|system|>` being obeyed by the text after `<|assistant|>`.* The behavior was **learned**, not wired in. That is also why system prompts can be ignored or overridden — they have no special enforcement; they are context competing with everything else.

### Simulating a system prompt in this base model

You can imitate the shape of this right now, with no code changes, by folding an instruction into the prefix you pass to [prompt.py](prompt.py):

```
Instruction: reply in Bengali.
User: আমি বাংলা
Assistant:
```

`encode_prompt` will tokenize whatever of that the char vocab contains, and `generate` will continue it. But it will be **weak**, for concrete reasons rooted in what we traced above:

- This model was trained only to continue Bengali/English text (via `get_batch`'s "predict the next character" objective). It has **never seen** the pattern "instruction → obedient answer," so it has no reason to treat the `Instruction:` line as a command rather than as more text to mimic.
- There are no role tokens. `<|system|>` and `<|assistant|>` aren't in the 89-character vocabulary, so `encode_prompt` would **drop** them (`c in gpt.stoi`), printing a notice. The model literally cannot see a role boundary.
- With `block_size = 64`, a long instruction eats into the context window (`idx[:, -block_size:]`), so it can even scroll out of view during a longer generation.

### What you'd actually have to add

To turn this base model into something that respects a system prompt like a real assistant, two ingredients are required — and neither is a clever prompt trick:

1. **Role tokens in the vocabulary.** Add dedicated tokens such as `<|system|>`, `<|user|>`, `<|assistant|>`, and an end-of-turn token, and grow `nn.Embedding(vocab_size, n_embd)` and `lm_head` to match. These give the model an unambiguous, un-droppable signal for "instructions start here" / "your turn to answer."
2. **Instruction fine-tuning data.** Continue training (same next-token loss, same `GPT.forward`) on many `<|system|>…<|user|>…<|assistant|>…` conversations so the model *learns* that text after `<|assistant|>` should honor the text after `<|system|>` and `<|user|>`. Optionally follow with preference tuning to sharpen "helpful" behavior.

The inference loop — `generate` in [gpt.py](gpt.py), driven by [prompt.py](prompt.py) — would not change at all. You'd just format the input with the role tokens and let the model continue after `<|assistant|>`. The magic of chat models isn't a new algorithm layered on top of next-token prediction; it's next-token prediction **trained on the right data, over the right special tokens.**

---

## One-screen recap (the real example)

```
INPUT   "আমি বাংলা "                     your prefix — no roles, no system prompt
   │  encode()  (stoi: char → int)
   ▼
IDS     [56, 75, 84, 1, 73, 83, 53, 78, 83, 1]                 shape (1, 10)
   │  token_embedding_table (89×96)  +  position_embedding_table (64×96)
   ▼
X       (1, 10, 96)                                            B=1, T=10, C=96
   │  4 × Block:  pre-norm → 4-head self-attention → + residual
   │              pre-norm → feed-forward 96→384→96   → + residual
   ▼
X       (1, 10, 96)
   │  ln_f  →  lm_head (96 → 89)
   ▼
LOGITS  (1, 10, 89)   ──take last position──▶  (1, 89)
   │  / temperature  →  (top_k)  →  softmax  →  multinomial sample
   ▼
NEXT    শ   (p = 0.9999)   ──append──▶  ids (1, 11)   ──loop 'til done──▶ …
   │  decode()  (itos: int → char)
   ▼
OUTPUT  "আমি বাংলা শিখছি (ami bangla shikhchhi) - I am learning Bengali …"
```

Everything above is one mechanism — **predict the next character, sample it, append, repeat** —
run on a base model that only ever learned to continue text. A "system prompt" is not a new
mechanism; it is text that a *further-trained* chat model learned to treat as instructions.
