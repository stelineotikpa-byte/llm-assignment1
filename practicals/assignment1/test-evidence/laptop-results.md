# Laptop development comparison (not final GPU results)

From `practicals/`, using the existing `.venv/Scripts/python.exe` for `python` on Windows and setting `OMP_NUM_THREADS=4` and `MKL_NUM_THREADS=4` for both runs:

```bash
python -Bu assignment1/code/train.py --config assignment1/configs/laptop.json --data data/a1/laptop --out runs/laptop-baseline --device cpu
python -Bu assignment1/code/train.py --config assignment1/configs/laptop.json --data data/a1/laptop --out runs/laptop-variant --device cpu --activation gelu
python -B assignment1/code/tools.py plot-runs runs/laptop-baseline runs/laptop-variant --out assignment1/test-evidence/laptop-comparison.png
```

Both runs completed 500 steps and 512,000 tokens, with 4,096 vocabulary entries and 950,912 parameters. Metrics come from each run's `metrics.jsonl`. Best BPB occurred at the final evaluation in both runs.

| Activation | Initial validation loss | Final validation loss | Best validation BPB | Trainer runtime (s) |
|---|---:|---:|---:|---:|
| SiLU | 8.34049 | 6.91339 | 2.62390 | 36.77 |
| GELU | 8.34035 | 6.81589 | 2.58690 | 40.59 |

[GELU had lower loss and BPB on this laptop split](laptop-comparison.png), and took 3.82 seconds longer in this single CPU comparison. This result is not evidence that the effect will hold at the final scale or on GPU. No student hypothesis was recorded before the laptop variant run; record a hypothesis before launching the final GPU runs and distinguish it from the observed laptop results.

Logs, checkpoints, and source snapshots are preserved under `practicals/runs/laptop-baseline/` and `practicals/runs/laptop-variant/`.
