"""
prompt.py — load a trained model and continue text you type.

Prereq: run `python gpt.py` first so a checkpoint (model.pt) exists. This script
reuses everything from gpt.py (the GPT class, the tokenizer, the config) via a
plain import — that works because gpt.py guards its training under
`if __name__ == "__main__":`.

Usage:
    python prompt.py "To be, or not"     # one-shot: continue this prefix
    python prompt.py                      # interactive: type prefixes, Ctrl-C to quit

Tune generation from gpt.py's config (sample_temperature, sample_top_k) or the
constants just below.
"""

import sys
import os
import torch

# Print UTF-8 so Bengali (and any non-ASCII) output doesn't crash on consoles
# that default to a legacy codec like Windows cp1252.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import gpt  # reuses GPT, encode/decode, config — no training thanks to the __main__ guard

# How much to generate per prompt, and the sampling settings (default to gpt.py's).
MAX_NEW_TOKENS = 300
TEMPERATURE = gpt.sample_temperature
TOP_K = gpt.sample_top_k


def load_model():
    if not os.path.exists(gpt.checkpoint_path):
        sys.exit(f"No checkpoint at {gpt.checkpoint_path!r}. Run `python gpt.py` first to train one.")
    model = gpt.GPT().to(gpt.device)
    model.load_state_dict(torch.load(gpt.checkpoint_path, map_location=gpt.device))
    model.eval()  # turn off dropout for deterministic-ish inference
    return model


def encode_prompt(raw):
    """Turn the user's text into token ids the model understands.

    For the char tokenizer, silently drop characters the model has never seen
    (they aren't in the vocabulary). An empty prompt falls back to token 0 so the
    model has something to start from.
    """
    if gpt.tokenizer_type == "char":
        cleaned = "".join(c for c in raw if c in gpt.stoi)
        if cleaned != raw:
            print(f"  (dropped {len(raw) - len(cleaned)} char(s) not in the model's vocabulary)")
        raw = cleaned
    ids = gpt.encode(raw) if raw else [0]
    return torch.tensor([ids], dtype=torch.long, device=gpt.device)


def continue_text(model, raw):
    context = encode_prompt(raw)
    out = model.generate(context, max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE, top_k=TOP_K)
    return gpt.decode(out[0].tolist())


def main():
    model = load_model()
    print(f"Loaded {gpt.checkpoint_path} (tokenizer={gpt.tokenizer_type}, device={gpt.device})")

    if len(sys.argv) > 1:
        # One-shot mode: everything after the script name is the prompt.
        raw = " ".join(sys.argv[1:])
        print("\n" + continue_text(model, raw))
        return

    # Interactive mode.
    print("Type a prompt and press Enter (Ctrl-C to quit).\n")
    try:
        while True:
            raw = input(">>> ")
            print("\n" + continue_text(model, raw) + "\n")
    except (KeyboardInterrupt, EOFError):
        print("\nbye.")


if __name__ == "__main__":
    main()
