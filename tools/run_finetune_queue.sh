#!/usr/bin/env bash
# Run fine-tuning jobs from a list, several at a time, keeping the GPU full.
#
#     tools/run_finetune_queue.sh JOBS DURING AFTER
#
# JOBS has one job per line: a config path, optionally followed by a seed (passed as --seed).
# A job whose results file already exists is skipped, so the queue can be restarted after a crash.
# At most DURING jobs run while pretraining is running (its PID in runs/pretrain.pid), and at most
# AFTER once it has finished. Jobs start at least STAGGER seconds apart (default 120), so they
# don't all compile at once and later ones reuse the compiled kernels in torch's cache. Each job
# logs to runs/<name>.log. Returns when every job has ended.
set -u
jobs_file=$1 during=$2 after=$3 stagger=${STAGGER:-120}
mkdir -p runs

pretraining() { [ -f runs/pretrain.pid ] && kill -0 "$(cat runs/pretrain.pid)" 2>/dev/null; }
slots() { if pretraining; then echo "$during"; else echo "$after"; fi; }
pids=()
reap() {
  local alive=() p
  for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive+=("$p"); done
  pids=("${alive[@]}")
}

while read -r config seed; do
  [ -z "$config" ] && continue
  name=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$config")
  results=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1])).get('results_dir', 'results/baselines'))" "$config")
  args=(--config "$config")
  if [ -n "${seed:-}" ]; then
    name="$name-seed$seed"
    args+=(--seed "$seed")
  fi
  if [ -f "$results/$name.json" ]; then
    echo "skip $name: results exist"
    continue
  fi
  while reap; [ "${#pids[@]}" -ge "$(slots)" ]; do sleep 30; done
  echo "$(date -u +%H:%M:%S) start $name"
  nohup python tools/train_tiger.py "${args[@]}" > "runs/$name.log" 2>&1 &
  pids+=($!)
  sleep "$stagger"
done < "$jobs_file"

while reap; [ "${#pids[@]}" -gt 0 ]; do sleep 30; done
echo "$(date -u +%H:%M:%S) queue done"
