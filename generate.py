"""Generate stories from a checkpoint, on GPU or CPU.

    python3 generate.py runs/baseline/checkpoint.pt --prompt "Once upon a time"
    python3 generate.py runs/baseline/checkpoint.pt  # interactive prompts

The tokenizer is stored in the checkpoint. Keep the matching model.py.
"""
import argparse
import json
import math
import re

import torch
from model import GPT, GPTConfig


def byte_to_char():
    """GPT-2's byte alphabet: each byte 0-255 is written as one printable character."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1),
                 *range(ord("®"), ord("ÿ") + 1)]
    others = [b for b in range(256) if b not in printable]
    chars = printable + [256 + i for i in range(len(others))]
    return {b: chr(c) for b, c in zip(printable + others, chars)}


BYTE_TO_CHAR = byte_to_char()
CHAR_TO_BYTE = {c: b for b, c in BYTE_TO_CHAR.items()}
# GPT-2's rule for cutting text into words before BPE: a word keeps its leading space.
WORDS = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+""")


class Tokenizer:
    """Byte-level BPE (the GPT-2 scheme) read from a Hugging Face tokenizer.json."""

    def __init__(self, text):
        self.json = text                                # kept so it can be saved in the checkpoint
        spec = json.loads(text)["model"]
        self.vocab = spec["vocab"]                      # token string -> ID
        self.vocab_size = max(self.vocab.values()) + 1
        self.eos = self.vocab["<|endoftext|>"]          # ends a story
        merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in spec["merges"]]
        self.rank = {pair: r for r, pair in enumerate(merges)}  # earlier merge = lower rank
        self.bytes = [b""] * self.vocab_size            # the bytes each token stands for
        for token, i in self.vocab.items():
            if i != self.eos:
                self.bytes[i] = bytes(CHAR_TO_BYTE[c] for c in token)

    def bpe(self, word):
        """Start from single bytes; repeatedly merge the adjacent pair learned earliest."""
        parts = list(word)
        while len(parts) > 1:
            rank, i = min((self.rank.get(pair, math.inf), i)
                          for i, pair in enumerate(zip(parts, parts[1:])))
            if rank == math.inf:
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return parts

    def encode(self, text):
        ids = []
        for word in WORDS.findall(text):
            chars = "".join(BYTE_TO_CHAR[b] for b in word.encode("utf-8"))
            ids += [self.vocab[part] for part in self.bpe(chars)]
        return ids

    def decode(self, ids):
        return b"".join(self.bytes[i] for i in ids).decode("utf-8", errors="replace")


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), Tokenizer(checkpoint["tokenizer"])


@torch.no_grad()
# def next_token(model, ids, temperature=0.8, generator=None): # commented out for MHA KV
def next_token(model, ids, temperature=0.8, generator=None, cache=None): # MHA KV
    """Read the last `context` tokens, then sample the next token from the softmax.

    Temperature below 1 makes likely tokens more likely; above 1 flattens the choice.
    """
    # device = next(model.parameters()).device
    # window = torch.tensor([ids[-model.config.context:]], device=device)
    # logits = model(window)[0, -1].float()               # scores for the token after the last
    ## MHA KV
    device = next(model.parameters()).device
    context = model.config.context

    if cache is None or not cache:
        input_ids = ids[-context:]
    elif len(ids) > context:
        # The window shifted. Rebuild to match full-window generation exactly.
        cache.clear()
        input_ids = ids[-context:]
    else:
        input_ids = ids[-1:]

    window = torch.tensor([input_ids], device=device)
    logits = model(window, cache=cache)[0, -1].float()
    ## MHA KV
    probs = (logits / temperature).softmax(-1)
    return torch.multinomial(probs, 1, generator=generator).item()


def generate(model, tokenizer, prompt, max_tokens=256, temperature=0.8, generator=None, stream=False):
    """Sample one token at a time, append it and repeat, until end-of-story."""
    ids = [tokenizer.eos] + tokenizer.encode(prompt)    # EOS first: the model starts a new story
    cache = {} # MHA KV
    for _ in range(max_tokens):
    #     token = next_token(model, ids, temperature, generator) # commented out for MHA KV
        token = next_token(model, ids, temperature, generator, cache=cache)
        if token == tokenizer.eos:
            break
        ids.append(token)
        if stream:
            print(tokenizer.decode([token]), end="", flush=True)
    return tokenizer.decode(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--prompt", help="omit to type prompts interactively")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model, tokenizer = load_model(args.checkpoint, args.device)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    while True:
        prompt = args.prompt
        if prompt is None:
            try:
                prompt = input("prompt (Enter to quit)> ")
            except EOFError:
                break
            if not prompt:
                break
        for _ in range(args.samples):
            print(prompt, end="", flush=True)
            generate(model, tokenizer, prompt, args.max_tokens, args.temperature, generator, stream=True)
            print("\n")
        if args.prompt is not None:
            break


if __name__ == "__main__":
    main()
