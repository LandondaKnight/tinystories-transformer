# Experiment notes

Source: the original submission report and recorded `runs.csv`, configurations, metrics and logs. See `results/runs/` for the available run artifacts. The baseline source snapshot is not present in the uploaded archive, so it is not reconstructed from the final model. Some historical run records have partial metrics or no detailed files; missing values are left unchanged.

## Selected findings

| Job(s) | Experiment | Outcome |
|---|---|---|
| 1235414 / 1235504 | 5k baseline vs 2× MLP width | Faster training (629,702 → 654,736 tok/s) but worse validation (0.63002 → 0.64167). Rejected. |
| 1235928 / 1235943 / 1235944 | MHA / GQA / MQA cache | MHA retained for faster generation among these trials. |
| 1235928 / 1235991 | Manual vs PyTorch attention | Training throughput rose from 523,221 to 616,610 tok/s; memory fell from 1.765 to 1.489 GB with small quality change. |
| 1242928 / 1242944 | Muon vs AdamW at tested settings | AdamW faster but worse validation; Muon retained. |
| 1243088 / 1243098 | Six vs seven layers, width 352, seed 42 | Seven layers improved validation slightly but reduced training and generation throughput. Six retained. |
| 1243124 / 1243127 | 20k, LR 0.002, different seeds | 0.49388 vs 0.49406 bits/byte. |

## Recorded final recipe

Job 1243124, A100 80GB PCIe, PyTorch 2.10.0+cu126. The original report records `module load pytorch/2.10.0` and the following command (personal cluster path omitted):

```bash
sbatch --job-name=20k-lr2e3 run.slurm --width 352 --layers 6 --lr 0.0020 --attention pytorch --kv-heads 8 --heads 8 --seed 42 --steps 20000
```

The submitted Slurm wrapper still referenced PyTorch 2.6.0. Its final log shows a module conflict, while the final config confirms PyTorch 2.10.0. The repository wrapper therefore leaves environment selection to the user and omits the course-specific account and partition. The five original Python source files are unchanged.

## Metrics and caveats

- Final and baseline both trained on 163,840,000 tokens. Baseline job 1235377 used seed 1337 and PyTorch 2.6.0+cu124; final job 1243124 used seed 42 and PyTorch 2.10.0+cu126.
- Quick validation in training logs evaluates a subset (65,536 tokens) and is not the full validation score.
- The results are historical measurements, not newly reproduced GPU benchmarks.
- The model's built-in checks cover causal masking, attention equivalence, cache parity and a sliding-window case. Its printed cross-attention leakage check uses the default model configuration (cross-attention disabled); it is not proof of enabled cross-attention correctness.
- Raw Slurm console logs, course report/video, checkpoint, supplied tokenizer, Windows metadata and duplicate CSV were excluded from this repository package. Retain the original submission privately.
