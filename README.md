# Fundamentals of LLMs — Assignment 1

This assignment compares SiLU and GELU in the gated feed-forward layer of a small GPT. Both final models trained for 30,518 updates (500,006,912 tokens each) on one RTX 2080 Ti per run.

- [Final report (one-page PDF)](practicals/assignment1/report.pdf) · [Markdown source](practicals/assignment1/report.md)
- [Public Hugging Face model repository](https://huggingface.co/Steline/llm-assignment1): `baseline/` contains SiLU and `variant/` contains GELU.
- Full verified revision: [`3f7f15e955599dded0efd0b8b33b466daa6ba0e1`](https://huggingface.co/Steline/llm-assignment1/tree/3f7f15e955599dded0efd0b8b33b466daa6ba0e1) · [Official upload receipt](a1-receipt.json)
- [Tests and deliberate-bug evidence](practicals/assignment1/test-evidence/README.md) · [Final GPU metrics](practicals/assignment1/gpu-results/results-a1-gpu/summary.json)

## Reproduce the assignment

Follow the [environment setup](practicals/setup.md) and [official assignment instructions](practicals/assignment1/assignment.md) to download the pinned data, split it (validation fraction `0.01`, seed `0`), train the 4,096-token tokenizer once, and prepare the laptop and final data. The dataset, environments, and checkpoints are intentionally not in Git.

With the course environment active, from `practicals/`:

```bash
uv pip install -r assignment1/code/requirements.txt
python -B -m pytest assignment1/tests -q -p no:cacheprovider
python assignment1/code/train.py --config assignment1/configs/laptop.json --data data/a1/laptop --out runs/repro-silu --device cpu
python assignment1/code/train.py --config assignment1/configs/laptop.json --data data/a1/laptop --out runs/repro-gelu --device cpu --activation gelu
```

Use fresh output directories. See [laptop commands and results](practicals/assignment1/test-evidence/laptop-results.md) and the [GSC1 instructions](practicals/assignment1/test-evidence/gsc1-plan.md) for running the final configurations and plotting their logs. The report describes agent use.
