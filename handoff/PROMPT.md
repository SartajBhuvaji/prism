# Prompt for the GPU agent

Sent to the agent that runs `docs/experiments/pretrain-100m.md`. This folder is removed before
the branch is merged.

```
You're picking up a GPU experiment for the Prism repo (github.com/SartajBhuvaji/prism, private).

Branch: pretrain-100m
Runbook: docs/experiments/pretrain-100m.md. Follow it step by step.

What it is: pretrain a 104M-parameter decoder-only recommender on 111M Amazon purchases across
17 categories, test it in domain and zero-shot on the 2014 Beauty/Sports/Toys benchmarks, then
fine-tune it on each benchmark against the same model trained from scratch (six runs).

Setup
- Clone the repo and check out pretrain-100m.
- The inputs are in the private Hugging Face repo sartajbhuvaji/prism-experiment-artifacts. You
  need a read token in HF_TOKEN. Never print the token or write it to any file, log or commit.
- The runbook's step 1 downloads the inputs and checks them against SHA256SUMS. Stop if a check
  fails.

Speed and utilization
- The configs already turn on the fast paths: causal FlashAttention (no padding mask), bfloat16,
  torch.compile, fused AdamW, two micro-batches of 512 per step. The runbook's "Speed and
  utilization" section explains them.
- Use every CPU core where the runbook says (the data build). Keep the GPU busy: if pretraining
  averages below 90% GPU utilization after its first validation check, run the from-scratch
  controls alongside it, as step 5 describes. Fine-tuning runs go two at a time (step 6).
- Fallbacks, in this order, each a one-line config change you commit: if torch.compile fails, set
  compile: false; if training runs out of GPU memory, set gradient_checkpointing: true. Report
  which, if any, you needed.

Rules
- Don't change code or configs beyond those two fallbacks.
- If anything else fails (a test, a checksum, a crash that isn't one of the above, a sanity
  check), stop and write it up in handoff/REPORT.md rather than working around it.
- Start long jobs with nohup, as the runbook shows. Check in on them periodically; don't sit in a
  blocking wait.
- Run every result from a clean checkout. The results files record git_dirty, and it must be
  false.

When done
- Commit what the runbook's "What gets committed" section lists:
  - results/pretrain/decoder-100m.json
  - the six results/baselines/decoder-100m-*.json files
  - handoff/ with the logs, the GPU monitor CSV and REPORT.md
- Commit nothing under data/, models/ or runs/.
- Upload the pretrained checkpoint to HF only if your token can write; otherwise say where it is.
- Commit as: git -c user.name="Sartaj Bhuvaji" -c user.email=sbhuvaji@seattleu.edu commit ...
  No AI or assistant attribution anywhere: no Co-Authored-By lines, no "generated with" lines.
- Don't name the machine's hosting or cloud provider in commits, files or the report. The GPU
  model is fine.
- Push to pretrain-100m. Don't open or merge a pull request.
- Finish with a short summary:
  - the GPU;
  - wall times;
  - training speed (steps/s) and peak memory;
  - mean GPU utilization during pretraining;
  - which fallbacks, if any, you needed;
  - pass or fail for each sanity check;
  - the headline numbers from REPORT.md.
```
