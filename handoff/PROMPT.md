# Prompt for the GPU agent

Sent to the agent that runs `docs/experiments/finetune-and-release.md`. This folder is removed
before the branch is merged.

```
You're picking up a GPU experiment for the Prism repo (github.com/SartajBhuvaji/prism, private).

Branch: finetune-release
Runbook: docs/experiments/finetune-and-release.md. Follow it step by step.

What it is: two jobs that share one GPU. (1) A fine-tuning sweep: 36 short runs that fine-tune
our pretrained 104M recommender (and the same model from random weights) on three small
benchmarks at different learning rates and dropout, then three seeds of the best settings. (2)
Pretraining the 104M model we will publish, on all 21 Amazon product categories, for up to
300,000 steps. The sweep runs beside the pretraining.

Setup
- Clone the repo and check out finetune-release.
- The inputs, including the pretrained checkpoint, are in the private Hugging Face repo
  sartajbhuvaji/prism-experiment-artifacts. HF_TOKEN must be able to write to it: step 8 uploads
  the checkpoints we keep. Never print the token or write it to any file, log or commit.
- Step 1 checks every input against its SHA256SUMS. Stop if a check fails.

Speed and utilization (we want the GPU fully used)
- The configs turn on the fast paths: causal FlashAttention, bfloat16, torch.compile, fused AdamW.
- The runbook adapts to the GPU's memory; follow its commands as written. On a GPU with 120 GB or
  more: pretraining with the whole batch in one pass (--accumulate 1), CUDA MPS if the machine
  has it, 2 fine-tuning runs beside pretraining and 4 at a time once it has finished.
- Use every CPU core for the data build (step 3).
- Fallbacks: if torch.compile fails, set compile: false as step 5 describes and commit; if
  pretraining runs out of memory with --accumulate 1, rerun it with --accumulate 2. If
  pretraining fails to start under MPS, stop MPS and go on without it. Report which you needed.

Rules
- Don't change code or configs beyond those fallbacks.
- If anything else fails (a test, a checksum, a crash that isn't one of the above, a sanity
  check), stop and write it up in handoff/REPORT.md rather than working around it. A fine-tuning
  run that runs out of memory is not a failure: rerun its queue later, as the runbook says.
- Start long jobs with nohup, as the runbook shows. Check in on them periodically; don't sit in a
  blocking wait.
- Run every result from a clean checkout. The results files record git_dirty, and it must be
  false.

Before you finish
- Step 8 must have uploaded and verified the release checkpoint and the six chosen fine-tuned
  checkpoints. The machine is shut down after you finish and everything on it is lost, so
  confirm each "verified" line before reporting.

When done
- Commit what the runbook's "What gets committed" section lists:
  - results/pretrain/decoder-100m-release.json
  - results/finetune/ (36 sweep results, 12 seed results, recipe.json)
  - handoff/ with the logs, runs/chosen.txt, the GPU monitor CSV and REPORT.md
- Commit nothing under data/, models/ or runs/.
- Commit as: git -c user.name="Sartaj Bhuvaji" -c user.email=sbhuvaji@seattleu.edu commit ...
  No AI or assistant attribution anywhere: no Co-Authored-By lines, no "generated with" lines.
- Don't name the machine's hosting or cloud provider in commits, files or the report. The GPU
  model is fine.
- Push to finetune-release. Don't open or merge a pull request.
- Finish with a short summary:
  - the GPU and wall times;
  - pretraining speed (steps/s), peak memory, and the step it stopped at;
  - mean GPU utilization;
  - which fallbacks, if any, you needed, and whether MPS was on;
  - the chosen recipe for each start;
  - test Recall@10 per benchmark, mean and standard deviation over three seeds, for each start;
  - pass or fail for each sanity check;
  - each uploaded folder and whether it verified.
```
