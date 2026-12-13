# Fundamentals of LLMs — Assignment 1

This assignment compares SiLU and GELU in the gated feed-forward layer of a small GPT. Both final models trained for 30,518 updates (500,006,912 tokens each) on one RTX 2080 Ti per run.

- [Final report (one-page PDF)](practicals/assignment1/report.pdf) · [Markdown source](practicals/assignment1/report.md)
- [Public Hugging Face model repository](https://huggingface.co/Steline/llm-assignment1): `baseline/` contains SiLU and `variant/` contains GELU.
- Full verified revision: [`af985d42434665cf1d38ab3a995bdbbe48d413e6`](https://huggingface.co/Steline/llm-assignment1/tree/af985d42434665cf1d38ab3a995bdbbe48d413e6) · [Upload receipt](a1-receipt.json)
- [Tests and deliberate-bug evidence](practicals/assignment1/test-evidence/README.md) · [Final GPU metrics](practicals/assignment1/gpu-results/results-a1-gpu/summary.json)

## Reproduction Instructions

Follow the [environment setup](practicals/setup.md) and [official assignment instructions](practicals/assignment1/assignment.md) to download the pinned data, split it (validation fraction `0.01`, seed `0`), train the 4,096-token tokenizer once, and prepare the laptop and final data. The dataset, environments, and checkpoints are intentionally not in Git.

With the course environment active, from `practicals/`:

```bash
uv pip install -r assignment1/code/requirements.txt
python -B -m pytest assignment1/tests -q -p no:cacheprovider
python assignment1/code/train.py --config assignment1/configs/laptop.json --data data/a1/laptop --out runs/repro-silu --device cpu
python assignment1/code/train.py --config assignment1/configs/laptop.json --data data/a1/laptop --out runs/repro-gelu --device cpu --activation gelu
```

Use fresh output directories. See [laptop commands and results](practicals/assignment1/test-evidence/laptop-results.md) and the [GSC1 instructions](practicals/assignment1/test-evidence/gsc1-plan.md) for running the final configurations and plotting their logs. The report describes agent use.
