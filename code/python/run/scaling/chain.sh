#!/bin/bash
# One GPU, one sequential chain. Usage: chain.sh <gpu> <jobs_file>
GPU=$1
JOBS=$(readlink -f "$2")
ROOT=/97/fr/tracealloc
ADAPTERS=/98/fr_orbit_x_v2/tracealloc_runs
L_INIT=/raid/fr_codex_scaler_next_20261202/frontier_balance_v1/paired_order_v2/seed17_L/checkpoints/final
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/home/fr/scaler-aij/research_next_20261201_staging/training_deps:/97/fr/tracealloc/python/envs
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
cd $ROOT
mkdir -p logs
wait_free() {
  for i in $(seq 1 300); do
    used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "${used:-99999}" -lt 2500 ]; then return 0; fi
    sleep 60
  done
  return 1
}
while IFS='|' read -r tag pool seed budget; do
  [ -z "$tag" ] && continue
  if [ -f results/sc_${tag}_dev.json ]; then echo "[$(date +%H:%M)] skip $tag"; continue; fi
  wait_free || { echo "[$(date +%H:%M)] gpu$GPU busy, skip $tag"; continue; }
  echo "[$(date +%H:%M)] gpu$GPU train $tag"
  python3 python/train/train_alloc.py --pool data/pools/${pool}.jsonl --out $ADAPTERS --tag $tag \
      --seed $seed --batch 2 --accum 8 --lr 1e-5 --budget-target-tokens $budget \
      --adapter $L_INIT >> logs/${tag}.train.log 2>&1
  if [ ! -d $ADAPTERS/$tag/adapter ]; then echo "[$(date +%H:%M)] gpu$GPU train FAILED $tag"; continue; fi
  for pair in dev:dev_legacy ho:heldout_legacy nat:nat_legacy new:dev_new; do
    b=${pair%%:*}; f=${pair##*:}
    wait_free || true
    python3 python/eval/eval_bank.py --adapter $ADAPTERS/$tag/adapter --bank data/banks/$f.jsonl \
        --batch 8 --out results/sc_${tag}_${b}.json --tag sc_${tag}_${b} >> logs/${tag}.eval.log 2>&1 \
        || echo "[$(date +%H:%M)] gpu$GPU eval fail $tag $b"
  done
  echo "[$(date +%H:%M)] gpu$GPU done $tag"
done < $JOBS
echo "[$(date +%H:%M)] CHAIN_DONE gpu$GPU"
