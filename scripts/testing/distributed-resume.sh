#!/usr/bin/env bash
# Run after cargo build -p zigma-cli -p zigma-node. Tests real process restart.
set -euo pipefail
bin_dir="${ZIGMA_BIN_DIR:-target/debug}"
test_root="$(mktemp -d "${TMPDIR:-/tmp}/zigma-distributed.XXXXXX")"
worker_pid=""
cleanup() {
  if [[ -n "$worker_pid" ]]; then kill "$worker_pid" 2>/dev/null || true; wait "$worker_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
port=$((20000 + RANDOM % 20000))
start_worker() {
  "$bin_dir/zigma-node" --worker --listen "127.0.0.1:$port" >"$test_root/worker.log" 2>&1 &
  worker_pid=$!
  for _ in $(seq 1 100); do
    if (echo >"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then return; fi
    if ! kill -0 "$worker_pid" 2>/dev/null; then cat "$test_root/worker.log"; exit 1; fi
    sleep 0.1
  done
  cat "$test_root/worker.log"
  exit 1
}
run_train() {
  "$bin_dir/zigma-cli" --train --training-backend cpu --model-size micro --vocab-size 8 --d-model 8 --num-heads 2 --num-layers 2 --d-ff 12 --seq-len 4 --seed 7 --checkpoint-interval 1 --arch-worker "http://127.0.0.1:$port" "$@"
}
run_resume() {
  "$bin_dir/zigma-cli" --train --training-backend cpu --checkpoint-interval 1 --arch-worker "http://127.0.0.1:$port" "$@"
}
start_worker
run_train --steps 3 --checkpoint-dir "$test_root/full" >"$test_root/full.log" 2>&1
run_train --steps 1 --checkpoint-dir "$test_root/split" >"$test_root/split.log" 2>&1
cleanup
worker_pid=""
start_worker
run_resume --steps 3 --resume "$test_root/split/step_00000001" --checkpoint-dir "$test_root/resumed" >"$test_root/resumed.log" 2>&1
filter='{step,dataset_cursor,weights,optimizer_m,optimizer_v,worker:(.resume.worker | del(.trainer.max_steps,.trainer.checkpoint_interval_steps))}'
jq -S "$filter" "$test_root/full/step_00000003/checkpoint.json" >"$test_root/expected.json"
jq -S "$filter" "$test_root/resumed/step_00000003/checkpoint.json" >"$test_root/actual.json"
diff -u "$test_root/expected.json" "$test_root/actual.json"
printf 'Distributed CPU training and worker restart match exactly. Evidence: %s\n' "$test_root"
