# TinyStories Transformer

Training and optimizing a small GPT-style language model from random initialization on TinyStories. Developed by **Landon Knight** as an EE 4745 Neural Computing project at Louisiana State University (Fall 2026), using a course-provided starter implementation with a nanoGPT-derived structure.

## Results

The selected model reached **0.49388 validation bits per byte**, a **10.41% reduction** from the original baseline at the same 20,000 training steps and 163.84 million tokens. It was trained on one NVIDIA A100 80GB PCIe GPU in 418.2 seconds (6 min 58 s).

| Metric | Baseline | Final |
|---|---:|---:|
| Full validation bits/byte ↓ | 0.55124 | **0.49388** |
| Parameters | 6,884,608 | 14,782,944 |
| Training time (s) | 261.3 | 418.2 |
| Training throughput (tokens/s) | 629,229 | 405,610 |
| Peak training GPU memory (GB) | 1.765 | 2.019 |
| Time to first token (ms) | 2.611 | 3.436 |
| Generation throughput (tokens/s) | 378.36 | 325.26 |

The final configuration prioritizes validation quality rather than throughput. It uses more parameters and GPU memory and generates tokens more slowly than the baseline. The runs used the same GPU model and token budget but different seeds and PyTorch versions; this is a comparison of complete configurations, not an isolated architecture ablation.

![Validation comparison and final training history](docs/benchmark.png)

## Engineering contributions

- Implemented rotary position embeddings and key/value caching; compared multi-head, grouped-query and multi-query cache configurations.
- Evaluated manual attention versus PyTorch scaled dot-product attention and experimented with alternative attention and feed-forward designs.
- Tested model width, depth, learning rate, warmup, weight decay and optimizer choices, including Muon for two-dimensional transformer block weights and AdamW for remaining parameters.
- Benchmarked full validation quality, training throughput, peak GPU memory, first-token latency and generation throughput.
- Selected the final configuration after short experiments and full 20,000-step comparisons across several seeds and learning rates.

## Final architecture

| Setting | Value |
|---|---|
| Layers / width | 6 / 352 |
| Query / K/V heads | 8 / 8 |
| Context / vocabulary | 256 / 8,192 |
| Attention | PyTorch causal attention, full context |
| Optimizer | Muon + AdamW |
| Peak learning rate | 0.002 |
| Warmup / weight decay | 200 steps / 0.1 |
| Batch size / seed | 32 / 42 |
| Training steps | 20,000 |

Sliding-window attention, mixture of experts and cross-attention were disabled in the selected final run.

## Repository contents

- `model.py` — GPT architecture, attention, cache and built-in correctness checks.
- `train.py` — training loop, optimization and validation.
- `generate.py` — tokenizer and autoregressive generation.
- `measure.py` — training and inference benchmarking.
- `run.slurm` — portable Slurm job template; configure your site environment.
- `download_results.py` — original LONI result retrieval utility.
- [`results/runs.csv`](results/runs.csv) — experiment index, including failed runs.
- [`results/runs/`](results/runs/) — available original per-run metrics, configs, training logs and generated examples.
- [`docs/experiments.md`](docs/experiments.md) — selected experiment findings and limitations.
- [`data/README.md`](data/README.md) — required external training inputs.

## Setup and execution

The final run used PyTorch 2.10.0+cu126 on LONI QB4. Use a compatible Python/PyTorch environment; GPU training requires a CUDA-enabled installation. The requirements file has been updated from the older starter version to support the final optimizer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 model.py
```

For training, place the authorized pretokenized `train.bin`, `val.bin`, and `tokenizer.json` in `data/`. The course files are not redistributed here. Then run:

```bash
python3 train.py --data data --out runs/final --width 352 --layers 6 \
  --lr 0.002 --attention pytorch --kv-heads 8 --heads 8 \
  --seed 42 --steps 20000 --optimizer muon --batch-size 32 \
  --context 256 --warmup 200 --weight-decay 0.1
```

On a Slurm cluster, configure the GPU partition, allocation/account and PyTorch environment for your site and pass the same training flags to `run.slurm`. See the [experiment notes](docs/experiments.md) for the recorded configuration.

After training, generate and benchmark from the checkpoint:

```bash
python3 generate.py runs/final/checkpoint.pt --device cpu --prompt "Once upon a time"
python3 measure.py runs/final/checkpoint.pt --device cuda
```

The checkpoint is not included. To use the original checkpoint locally, recover `runs/1243124/checkpoint.pt` from the original submission archive and provide its path to `generate.py`. The tokenizer is embedded in that checkpoint. Only load checkpoints you trust.

## Attribution and publication

This is a course project built on starter code following nanoGPT. The supplied MIT license notice for Andrej Karpathy is retained in `LICENSE`; it does not establish publication rights for all course materials. The repository is prepared for private staging until the instructor confirms redistribution rights for starter-derived code, results and generated samples. This project utilized AI assistance with troubleshooting, organizing results, figures and report drafting; model choices and trade-offs were selected by the student (me) Landon Knight.
