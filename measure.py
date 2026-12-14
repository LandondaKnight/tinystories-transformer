"""Measure training speed, GPU memory and generation latency.

    python3 measure.py runs/JOBID/checkpoint.pt
    python3 measure.py checkpoint.pt --device cpu

Saves measure-cuda.json or measure-cpu.json beside the checkpoint, including
validation bits/byte from result.json when available. Compare on the same hardware.
CPU runs measure generation only.
"""
import argparse
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import platform
import statistics
import time

import torch
from generate import load_model, next_token
from train import train_step, make_optimizers # added make_optimizers for optimizer choices


def timed(fn, device, repeats=5, warmup=2):
    """Median wall-clock seconds of fn() over `repeats` runs, after `warmup` untimed runs.
    GPU work is asynchronous, so wait for it to finish before reading the clock."""
    def wait():
        if device.type == "cuda":
            torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        wait()
        start = time.perf_counter()
        fn()
        wait()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def train_speed(model, batch_size=32, repeats=20, optimizer_name="adamw", weight_decay=0.1): # added optimizer_name and weight_decay for optimizer choices
    """Training tokens per second: train_step (BF16, as in train.py) on random tokens.
    Works on a copy, so the trained weights are not changed."""
    model = copy.deepcopy(model).train()
    device = next(model.parameters()).device
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    # optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4) # commented out for optimizer choices
    optimizers = make_optimizers(model, optimizer_name, lr=1e-4, weight_decay=weight_decay) # optimizer choices
    shape = (batch_size, model.config.context)
    x = torch.randint(0, model.config.vocab_size, shape, device=device)
    y = torch.randint(0, model.config.vocab_size, shape, device=device)
    torch.cuda.reset_peak_memory_stats()
    seconds = timed(lambda: train_step(model, optimizers, x, y, 1e-4, autocast), device, repeats)
    return dict(train_tokens_per_second=batch_size * model.config.context / seconds,
                train_ms_per_step=1000 * seconds,
                peak_memory_gb=torch.cuda.max_memory_allocated() / 1e9)


def first_token(model, tokenizer, prompt, repeats=10):
    """Seconds from the prompt text to the first sampled token (encode, one forward pass, sample)."""
    device = next(model.parameters()).device
    # return timed(lambda: next_token(model, [tokenizer.eos] + tokenizer.encode(prompt)), device, repeats)
    ## MHA KV
    return timed(
        lambda: next_token(model, [tokenizer.eos] + tokenizer.encode(prompt), cache={}),
        device,
        repeats,
    )
    ## MHA KV


def generate_speed(model, tokenizer, prompt, new_tokens=200, repeats=3):
    """New tokens per second for exactly `new_tokens` tokens; end-of-story does not stop it early.
    generate.py runs the whole window again for every new token (there is no cache), so this
    number falls as the story gets longer."""
    device = next(model.parameters()).device
    ids = [tokenizer.eos] + tokenizer.encode(prompt)

    # def write(): # commented out for MHA KV
    #     story = list(ids)
    #     for _ in range(new_tokens):
    #         story.append(next_token(model, story))

    ## MHA KV
    def write():
        story = list(ids)
        cache = {}
        for _ in range(new_tokens):
            story.append(next_token(model, story, cache=cache))
    ## MHA KV

    return new_tokens / timed(write, device, repeats, warmup=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--new-tokens", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32, help="batch for the training-speed test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, tokenizer = load_model(args.checkpoint, args.device)
    device = torch.device(args.device)
    torch.manual_seed(0)
    run_dir = Path(args.checkpoint).parent
    cpu = f"CPU ({platform.machine()}, {torch.get_num_threads()} threads)"
    result = dict(hardware=torch.cuda.get_device_name() if device.type == "cuda" else cpu,
                  parameters=sum(p.numel() for p in model.parameters()))
    if (run_dir / "result.json").exists():
        result["val_bits_per_byte"] = json.loads((run_dir / "result.json").read_text())["val_bits_per_byte"]
    # if device.type == "cuda":                           # training happens on the GPU only
    #     result.update(train_speed(model, args.batch_size)) # commented out for optimizer choices
    ## optimizer choices
    if device.type == "cuda":
        config_path = run_dir / "config.json"
        run_args = {}
        if config_path.exists():
            run_args = json.loads(config_path.read_text()).get("args", {})

        result.update(train_speed(
            model,
            args.batch_size,
            optimizer_name=run_args.get("optimizer", "adamw"),
            weight_decay=run_args.get("weight_decay", 0.1),
        ))
    ## optimizer choices
    result["first_token_ms"] = 1000 * first_token(model, tokenizer, args.prompt)
    result["generate_tokens_per_second"] = generate_speed(model, tokenizer, args.prompt, args.new_tokens)
    result.update(prompt=args.prompt, new_tokens=args.new_tokens)

    (run_dir / f"measure-{device.type}.json").write_text(json.dumps(result, indent=2))
    for key, value in result.items():
        if isinstance(value, float):
            value = f"{value:,.0f}" if value >= 1000 else f"{value:.4g}"
        print(f"{key:28s} {value}")


if __name__ == "__main__":
    main()
