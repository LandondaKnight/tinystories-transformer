"""Train from random weights, evaluate and generate three stories.

    python3 train.py --smoke --out runs/smoke
    python3 train.py --out runs/baseline

Reads train.bin, val.bin and tokenizer.json from --data.
Saves settings, logs, weights, scores and stories in --out.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from model import GPT, GPTConfig
from generate import Tokenizer, generate

QUICK_EVAL_TOKENS = 65536


def get_batch(data, batch_size, context, rng, device):
    """Pick batch_size random windows; y is x shifted left by one token."""
    starts = rng.integers(0, len(data) - context - 1, batch_size)
    x = np.stack([data[i:i + context] for i in starts]).astype(np.int64)
    y = np.stack([data[i + 1:i + context + 1] for i in starts]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def learning_rate(step, peak, warmup, steps):
    """Linear warmup to the peak, then cosine decay to 10% of the peak."""
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))

## differnt optimizer
def make_optimizers(model, optimizer_name, lr, weight_decay):
    muon_weights = []
    adamw_decay = []
    adamw_no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if optimizer_name == "muon" and name.startswith("blocks.") and param.ndim == 2:
            muon_weights.append(param)
        elif param.ndim >= 2:
            adamw_decay.append(param)
        else:
            adamw_no_decay.append(param)

    adamw = torch.optim.AdamW(
        [
            {"params": adamw_decay, "weight_decay": weight_decay},
            {"params": adamw_no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )
    optimizers = [adamw]

    if muon_weights:
        muon = torch.optim.Muon(
            muon_weights,
            lr=lr,
            weight_decay=weight_decay,
            momentum=0.95,
            adjust_lr_fn="match_rms_adamw",
            ns_steps=4,
        )
        optimizers.append(muon)

    return optimizers
## different optimizer
# def train_step(model, optimizer, x, y, lr, autocast): # commented out for different optimizer capablilites
#     """One update of every weight. Returns the training loss (nats/token)."""
#     for group in optimizer.param_groups:
#         group["lr"] = lr
#     with autocast:                                      # BF16 on the GPU
#         logits = model(x)                               # [B, T, vocab_size]
#         loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
#     optimizer.zero_grad(set_to_none=True)
#     loss.backward()
#     torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#     optimizer.step()
#     return loss
## different optimizer
def train_step(model, optimizers, x, y, lr, autocast):
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)

    with autocast:
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        ## MoE
        objective = loss
        if model.config.moe_experts:
            objective = loss + 0.01 * model.blocks[-1].mlp.balance_loss
        ## MoE

    # loss.backward() # replaced for MoE
    objective.backward() # MoE
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    for opt in optimizers:
        opt.step()

    return loss
## different optimizer


def summed_loss(model, data, starts, length):
    """Total cross-entropy (nats, FP32) for the windows data[s : s + length], s in starts."""
    device = next(model.parameters()).device
    x = np.stack([data[s:s + length] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1:s + length + 1] for s in starts]).astype(np.int64)
    logits = model(torch.from_numpy(x).to(device)).float()
    return F.cross_entropy(logits.flatten(0, 1), torch.from_numpy(y).to(device).flatten(),
                           reduction="sum").item()


@torch.no_grad()
def evaluate(model, data, context, token_bytes, batch_size=16):
    """Evaluate each token after the first once, in non-overlapping context windows.

    Convert total loss from nats to bits and divide by the target tokens' byte count.
    """
    model.eval()
    targets = len(data) - 1
    full = targets // context                           # number of full windows
    nats = 0.0
    for i in range(0, full, batch_size):
        starts = [w * context for w in range(i, min(i + batch_size, full))]
        nats += summed_loss(model, data, starts, context)
    if targets % context:                               # the leftover tokens at the end
        nats += summed_loss(model, data, [full * context], targets % context)
    model.train()
    return nats / token_bytes[data[1:]].sum() / math.log(2)


def quick_eval(model, data, context, token_bytes):
    """The same measurement on the first 64k validation tokens only: a fast
    progress check during training. It is not the final score."""
    return evaluate(model, data[:QUICK_EVAL_TOKENS + 1], context, token_bytes)


def train(model, optimizers, train_data, val_data, token_bytes, args, log_path):
    """The training loop. Writes a line to log.csv every 100 steps and adds
    quick_eval every eval_every steps. Returns the training time in seconds."""
    device = next(model.parameters()).device
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    context = model.config.context
    rng = np.random.default_rng(args.seed)
    log = open(log_path, "w")
    log.write("step,lr,train_loss,val_bpb_quick,seconds\n")
    started = time.time()
    for step in range(1, args.steps + 1):
        lr = learning_rate(step, args.lr, args.warmup, args.steps)
        x, y = get_batch(train_data, args.batch_size, context, rng, device)
        loss = train_step(model, optimizers, x, y, lr, autocast)
        evaluate_now = step % args.eval_every == 0 or step == args.steps
        if step % 100 == 0 or evaluate_now:
            quick = f"{quick_eval(model, val_data, context, token_bytes):.4f}" if evaluate_now else ""
            line = f"{step},{lr:.6f},{loss.item():.4f},{quick},{time.time() - started:.1f}"
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            ## MoE
            if evaluate_now and args.moe_experts:
                fractions = model.blocks[-1].mlp.expert_fractions.tolist()
                print(f"Expert use on last training batch: {fractions}", flush=True)
            ## MoE
    log.close()
    return time.time() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="new directory for this run")
    parser.add_argument("--data", default="data", help="folder with train.bin and val.bin")
    parser.add_argument("--smoke", action="store_true", help="20 tiny steps to test the setup")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=1000)
    # Model shape. To change a layer itself, edit model.py.
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=4) # testing MHA, GQA, MQA from slurm (sbatch run.slurm --kv-heads #)
    parser.add_argument("--window-size", type=int, default=None) # slide window 
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="muon") # optimizer choices
    parser.add_argument("--moe-experts", type=int, choices=(0, 2), default=0) # MoE number of experts choices
    parser.add_argument("--cross-attention", action=argparse.BooleanOptionalAction, default=False, help="enable prefix cross-attention in the final decoder block") # Cross Attention
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--attention", choices=("manual", "pytorch", "flex"), default="manual")
    args = parser.parse_args()
    if args.smoke:
        args.steps, args.batch_size, args.warmup, args.eval_every = 20, 4, 2, 10

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)             # never overwrite an earlier run
    # Read the files into memory once: random reads from a cluster file system are slow.
    loaded = time.time()
    train_data = np.fromfile(Path(args.data) / "train.bin", dtype=np.uint16)
    val_data = np.fromfile(Path(args.data) / "val.bin", dtype=np.uint16)
    print(f"loaded {len(train_data):,} training tokens in {time.time() - loaded:.0f} s")
    tokenizer = Tokenizer((Path(args.data) / "tokenizer.json").read_text())
    token_bytes = np.array([len(b) for b in tokenizer.bytes])
    token_bytes[tokenizer.eos] = 1                      # end-of-story counts as one byte

    config = GPTConfig(vocab_size=tokenizer.vocab_size, context=args.context, layers=args.layers,
                       width=args.width, heads=args.heads, attention=args.attention, kv_heads=args.kv_heads, 
                       window_size=args.window_size, moe_experts=args.moe_experts, cross_attention=args.cross_attention) ## edited to pass kv-heads, slide window, MoE
    model = GPT(config).to(device)
    # AdamW. Weight decay applies to the weight matrices, not to LayerNorm weights.
    # decay = [p for p in model.parameters() if p.ndim >= 2]
    # no_decay = [p for p in model.parameters() if p.ndim < 2]
    # optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, # commented out for optimizer choices
    #                                {"params": no_decay, "weight_decay": 0.0}],
    #                               lr=args.lr, betas=(0.9, 0.95))
    ## optimizer choices
    optimizers = make_optimizers(model, args.optimizer, args.lr, args.weight_decay)
    ## optimizer choices
    run = dict(args=vars(args), model=asdict(config),
               parameters=sum(p.numel() for p in model.parameters()),
               hardware=torch.cuda.get_device_name() if device == "cuda" else "CPU",
               torch=torch.__version__, train_tokens=len(train_data), val_tokens=len(val_data))
    (out / "config.json").write_text(json.dumps(run, indent=2))
    print(f"{run['parameters']:,} parameters on {run['hardware']}")

    train_seconds = train(model, optimizers, train_data, val_data, token_bytes, args, out / "log.csv")
    torch.save({"model": model.state_dict(), "config": asdict(config), "tokenizer": tokenizer.json},
               out / "checkpoint.pt")

    if args.smoke:
        bpb = quick_eval(model, val_data, config.context, token_bytes)
    else:
        bpb = evaluate(model, val_data, config.context, token_bytes)
    result = dict(steps=args.steps, tokens_seen=args.steps * args.batch_size * config.context,
                  parameters=run["parameters"], val_bits_per_byte=bpb,
                  train_seconds=round(train_seconds, 1), hardware=run["hardware"])
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    generator = torch.Generator(device=device).manual_seed(args.seed)
    stories = [generate(model.eval(), tokenizer, "Once upon a time", 256, 0.8, generator) for _ in range(3)]
    (out / "samples.txt").write_text("\n\n---\n\n".join(stories) + "\n")
    print(f"done: {out}")


if __name__ == "__main__":
    main()
