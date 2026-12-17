#!/bin/bash
# Poll the three repetition-control chains, pull every result JSON by basename,
# and exit 0 once all 24 cells are local.  Runs on the local machine.
set -u
KEY=/e/pyproject/rldata/tools/ssh/id_capg161_use
HOST="fr@10.130.142.21"
PORT=6303
OPTS="-i $KEY -P $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
SOPTS="-i $KEY -p $PORT -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
RES=/e/pyproject/rldata/tracealloc/results
LOG=/e/pyproject/rldata/tracealloc/logs/pull_canrep.log
mkdir -p "$RES" "$(dirname "$LOG")" /tmp/canrep_pull

want=24
for i in $(seq 1 34); do
  n=$(scp $OPTS "$HOST:/97/fr/tracealloc/results/sc_sc_canrep_*.json" /tmp/canrep_pull/ 2>/dev/null; ls /tmp/canrep_pull/*.json 2>/dev/null | wc -l)
  echo "[$(date +%H:%M)] iteration $i remote json $n" >> "$LOG"
  if [ "$n" -gt 0 ]; then
    for f in /tmp/canrep_pull/*.json; do
      b=$(basename "$f")
      [ -f "$RES/$b" ] && continue
      cp "$f" "$RES/$b"
      echo "  pulled $b" >> "$LOG"
    done
  fi
  have=$(ls "$RES"/sc_sc_canrep_*.json 2>/dev/null | wc -l)
  if [ "$have" -ge "$want" ]; then
    echo "[$(date +%H:%M)] all $have cells local" >> "$LOG"
    ssh $SOPTS "$HOST" "cp /97/fr/tracealloc/logs/sc_canrep_*.train.log /97/fr/tracealloc/logs/ 2>/dev/null; ls /97/fr/tracealloc/logs/sc_canrep_*.train.log | wc -l" >> "$LOG" 2>&1
    exit 0
  fi
  if ssh $SOPTS "$HOST" "grep -l FAILED /97/fr/tracealloc/logs/chain_rep_g*.log 2>/dev/null" >> "$LOG" 2>&1; then
    echo "[$(date +%H:%M)] a chain reported FAILED, stopping the poller" >> "$LOG"
    exit 2
  fi
  sleep 300
done
echo "[$(date +%H:%M)] poller timed out with $have cells" >> "$LOG"
exit 1
