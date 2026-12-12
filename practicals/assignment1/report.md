# Assignment 1 — SiLU versus GELU

**Data.** I reused one 4,096-token BPE tokenizer fit on training text. The reproducible whole-document split used seed **0** and a **1%** validation fraction: **535,601 training** and **5,440 validation** documents. A 1% holdout leaves almost all the data available for training while retaining thousands of documents for validation. A larger holdout would make repeated validation more expensive. The supplied preparation tool checks for exact document overlap between the splits.

**Experiment.** The variant changed only the gated feed-forward activation from SiLU to GELU; parameter count was unchanged. Saved settings confirm the same source, data, tokenizer, seed, batch size, learning-rate schedule, evaluation and float32 precision. Both runs started from random weights and finished all 30,518 updates. Based on the laptop check, the agent suggested that GELU might modestly lower validation BPB at the larger scale; this was not a student-authored hypothesis. CPU timing was not used to predict GPU runtime.

| Model (Slurm job) | Vocabulary | Parameters | Tokens processed | Final validation loss | Best validation BPB | Trainer runtime | Device |
|---|---:|---:|---:|---:|---:|---:|---|
| SiLU (5865833) | 4,096 | 27,795,968 | 500,006,912 | 3.25350 | 1.34464 | 5:04:00 | RTX 2080 Ti |
| GELU (5865834) | 4,096 | 27,795,968 | 500,006,912 | 3.26921 | 1.35114 | 4:23:50 | RTX 2080 Ti |

![Training and validation loss, validation BPB, and gradient norm](gpu-results/results-a1-gpu/comparison.png)

**Conclusion.** Both runs reached their best validation BPB at the final evaluation. SiLU finished **0.00649 BPB lower** (about 0.48% lower relative to GELU), reversing the laptop result. GELU finished about **40 minutes sooner** (13.2% less trainer time). This is one run per activation on a shared node, so the timing difference cannot be attributed to the activation alone, and the small quality gap could vary across seeds or datasets. No separate held-out test result is claimed.

**Agent use and sources.** The student chose the implementation approaches, test behaviors, deliberate bug, and ablation. The coding agent implemented those choices, ran checks and experiments, and drafted this report. Sources: lecturer’s [assignment](assignment.md), supplied model and training skeleton, and [GSC1 setup](../setup.md). See the [student tests and bug demonstration](test-evidence/README.md).
