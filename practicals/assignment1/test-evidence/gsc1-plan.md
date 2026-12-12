# Reproducing the final runs on GSC1

The original jobs, SiLU `5865833` and GELU `5865834`, completed successfully; see the [final report](../report.md) and [final metrics](../gpu-results/results-a1-gpu/summary.json). The commands below are for reproduction, not a request to resubmit those jobs. Connect to the university VPN or campus network and use your UNIGRAZonline username. Follow `../../setup.md` for the scratch workspace, `idea_stud` membership, GSC-local `.venv`, and GPU smoke test. Never copy the Windows `.venv` or share credentials.

From the local `practicals/` directory, set `GSC_USER` to your UNIGRAZonline username and upload the code and prepared token files:

```bash
HOST="$GSC_USER@l1.gsc1.uni-graz.at"
DEST="/cl_tmp/$GSC_USER/llm-course/fundamentals-of-llms-course/practicals"
ssh "$HOST" "mkdir -p '$DEST/data/a1'"
scp -r assignment1 "$HOST:$DEST/"
scp -r data/a1/final "$HOST:$DEST/data/a1/"
scp gpu-check.sbatch "$HOST:$DEST/"
```

On GSC1, from the destination directory, after setting up the environment:

```bash
sacctmgr -n show assoc user="$USER" format=Account,Partition,QOS
mkdir -p logs
sbatch gpu-check.sbatch
```

Use LF line endings for Slurm scripts. The original Windows transfer needed LF copies; `tr -d '\r' < assignment1/train.sbatch > assignment1/train.lf.sbatch` creates one without changing the starter. Apply the same conversion to `gpu-check.sbatch` before `sbatch` if needed. Verify the GPU check completed successfully before submitting either run. Use fresh output directories. Both commands use the lecturer's `final.json` and one RTX 2080 Ti; the variant changes only the activation.

```bash
sbatch assignment1/train.sbatch data/a1/final runs/a1-baseline
sbatch assignment1/train.sbatch data/a1/final runs/a1-variant --activation gelu
squeue -u "$USER"
sacct -j BASELINE_JOB_ID,VARIANT_JOB_ID --format=JobID,JobName,State,Elapsed,ExitCode
```

Inspect `logs/llm-student-*.out` and `.err`, and confirm both `metrics.jsonl` files end at step 30,518 and 500,006,912 tokens. Preserve logs, metadata, saved source, and checkpoints outside scratch. After transferring results, use `python assignment1/code/tools.py plot-runs runs/a1-baseline runs/a1-variant --out comparison.png` from `practicals/`. Report minimum validation BPB, final validation loss, and runtime from the completed runs; do not substitute the laptop results. Packaging can be done locally on GSC using `../submission.md`; public upload and submission require permission.
