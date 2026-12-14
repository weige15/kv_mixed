#!/bin/bash
# launch.sh STAGE NSHARD: one shard per GPU that has no compute process at claim time (never more than 4, CLAUDE.md).
cd "$(dirname "$0")"
stage=$1; n=${2:-3}
[ "$n" -le 4 ] || exit 2
mkdir -p ../work/logs
declare -A used
pids=()
for ((s = 0; s < n; s++)); do
  g=""
  while [ -z "$g" ]; do
    for i in 0 1 2 3 4 5 6 7; do
      [ -n "${used[$i]}" ] && continue
      [ -z "$(nvidia-smi --id=$i --query-compute-apps=pid --format=csv,noheader)" ] && { g=$i; break; }
    done
    [ -z "$g" ] && sleep 60
  done
  used[$g]=1
  uuid=$(nvidia-smi --id=$g --query-gpu=uuid --format=csv,noheader)
  echo "shard $s -> GPU $g"
  MY_UUID=$uuid HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$uuid PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ~/LM/.venv/bin/python -u worker.py $stage $s $n > ../work/logs/${stage}_$s.log 2>&1 &
  pids+=($!)
  sleep 5
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
echo "finished $stage, fail=$fail"
exit $fail
