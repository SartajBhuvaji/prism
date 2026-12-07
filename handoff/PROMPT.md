# Prompt for the GPU agent

Sent to the agent that runs `docs/experiments/finetune-and-release.md`. This folder is removed
before the branch is merged.

```
You're picking up a GPU experiment for the Prism repo (github.com/SartajBhuvaji/prism, private).
The machine has a B300.

Branch: finetune-release
Runbook: docs/experiments/finetune-and-release.md. Follow it step by step.

What it is: two jobs that share one GPU. (1) A fine-tuning sweep: 36 short runs that fine-tune
our pretrained 104M recommender (and the same model from random weights) on three small
benchmarks at different learning rates and dropout, then three seeds of the best settings. (2)
Pretraining the 104M model we will publish, on all 21 Amazon product categories, for up to
300,000 steps. The sweep runs beside the pretraining.

Setup
- Clone the repo and check out finetune-release.
- Step 0 installs torch 2.14.1's CUDA 13.0 build, which Blackwell GPUs need (it needs NVIDIA
  driver 580 or newer), transformers 5.26.0 and a C compiler for torch.compile. Use those
  versions.
- The inputs, including the pretrained checkpoint, are in the private Hugging Face repo
  sartajbhuvaji/prism-experiment-artifacts. HF_TOKEN must be able to write to it: step 8 uploads
  the checkpoints we keep. Never print the token or write it to any file, log or commit.
- Step 2 ends with tools/check_gpu.py, which compiles the 100M model and runs a few training
  steps. It must print "GPU check passed" before any long job starts.

Speed and utilization (we want the GPU fully used, all the time)
- The configs turn on the fast paths: causal FlashAttention, bfloat16, torch.compile, fused AdamW.
  Keep torch.compile on. Running without it is a last resort (see below), not a quick fallback.
- Step 4 sizes everything from the GPU's memory; on a B300 that is pretraining with the whole
  batch in one pass (--accumulate 1), 4 fine-tuning runs beside it and 8 once it has finished,
  with CUDA MPS if the machine has it.
- Use every CPU core for the data build (step 3).
- Watch nvidia-smi and runs/gpu_monitor.csv. If the GPU sits well below full use for long, for
  example memory is free and utilization is low with the queue waiting, find out why and fix it
  (e.g. raise the job counts by passing larger DURING/AFTER to tools/run_finetune_queue.sh). If
  pretraining's steps/s drops by more than about a third once the fine-tunes start, lower the
  number beside it. Say what you changed and why in the report.

When something fails: diagnose it, fix it, and keep going
- Read the error, find the cause, fix it, and rerun the step. Don't wait for us and don't leave
  the GPU idle. The usual cases:
  - Environment problems (missing packages, compiler, wrong CUDA build, driver, hf CLI flags,
    paths): fix the environment.
  - torch.compile failures: find the cause first (the C compiler, the torch or triton build, an
    inductor cache problem, an op it can't compile) and fix that. Run tools/check_gpu.py again
    to confirm. Only if you can't get it working, set compile: false as step 5 describes,
    commit, and go on.
  - Bugs in our code or scripts: fix them with the smallest change that works, add or adjust a
    test if it's simple, run pytest, commit the fix with a clear message, then rerun.
  - Out of GPU memory: pretraining goes to --accumulate 2; a fine-tuning run that dies is rerun
    when its queue restarts (finished runs are skipped). Lower the job counts if it repeats.
  - A checksum failure: download that input again once. If it still fails, stop and report it:
    the inputs must match.
- What you must not change, because it would change the experiment: the data, the model, the
  sweep's learning rates, dropout, batch sizes, step budgets, patience, seeds, evaluation, the
  recipe choice, or any results file by hand. If the only fix would change one of those, stop
  and write it up in handoff/REPORT.md instead.
- Commit every fix before rerunning, so results come from a clean checkout. The results files
  record git_dirty, and it must be false. A sanity check that fails on the numbers (not a crash)
  is reported, not fixed.
- In the report, list every problem you hit, its cause, what you changed and the commit.

Long jobs
- Start long jobs with nohup, as the runbook shows. Check in on them periodically; don't sit in a
  blocking wait. Pretraining should take about 9-14 hours; the sweep runs inside that.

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
  - the GPU, the tools/check_gpu.py output, and the wall times;
  - pretraining speed (steps/s) alone and with the fine-tunes beside it, peak memory, and the
    step it stopped at;
  - mean GPU utilization, and the job counts you ran with;
  - every problem you fixed (cause, change, commit), whether compile stayed on, and whether MPS
    was on;
  - the chosen recipe for each start;
  - test Recall@10 per benchmark, mean and standard deviation over three seeds, for each start;
  - pass or fail for each sanity check;
  - each uploaded folder and whether it verified.
```
