#!/bin/bash
# Boot watchdog for unified-memory nodes (DGX Spark / GB10). Polls MemAvailable on every node every 5 s and runs
# $TEARDOWN if any node drops below MINMEM GiB or stops answering ssh 3 times in a row. Exits on
# "Application startup complete" or a fatal line in the head's launch log.
#
#   NODES="head w1 w2 ..." SSH_OPTS="-i ~/.ssh/key" TEARDOWN="your-teardown-cmd" memwatch.sh <launch log> [MINMEM=5]
#
# Why: a node running out of unified memory during model load freezes hard (no ssh) before vLLM ever logs an OOM.
F="$1"; MINMEM="${2:-5}"
NODES=(${NODES:?set NODES to the node hostnames, head first})
SSH="ssh ${SSH_OPTS:-} -o BatchMode=yes -o ConnectTimeout=6"
TEARDOWN="${TEARDOWN:?set TEARDOWN to the command that stops the containers on all nodes}"
PAT='Application startup complete|CUDA out of memory|EngineDeadError|ValidationError|ibv_modify_qp|less than desired GPU memory|exited with code|WorkerProc failed|Engine core initialization failed'
declare -A fails; declare -A minav
teardown() { echo "$(date +%T) WATCHDOG: $1 -> teardown"; timeout 200 bash -c "$TEARDOWN"; echo "RESULT=$2"; exit 2; }
for i in $(seq 1 1440); do
  line="$(date +%T)"
  for n in "${NODES[@]}"; do
    a=$(timeout 10 $SSH "$n" "awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo" 2>/dev/null)
    if [ -z "$a" ]; then fails[$n]=$(( ${fails[$n]:-0} + 1 )); line="$line $n=?"
      [ ${fails[$n]} -ge 3 ] && teardown "$n ssh dead" ABORT_SSH; continue; fi
    fails[$n]=0; [ "$a" -lt "${minav[$n]:-999}" ] && minav[$n]=$a; line="$line $n=$a"
    [ "$a" -lt "$MINMEM" ] && teardown "$n memavail ${a}G" ABORT_MEM
  done
  [ $((i % 12)) -eq 0 ] && echo "$line"
  hit=$(grep -a -m1 -E "$PAT" "$F" 2>/dev/null)
  if [ -n "$hit" ]; then
    echo "$line"; echo "HIT: ${hit:0:300}"
    echo "min memavail (GiB): $(for n in "${NODES[@]}"; do printf '%s=%s ' $n ${minav[$n]}; done)"
    case "$hit" in *"Application startup complete"*) echo RESULT=READY; exit 0;; *) teardown "fatal log line" FAIL;; esac
  fi
  sleep 5
done
echo RESULT=TIMEOUT
