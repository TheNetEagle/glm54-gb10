#!/bin/bash
# GLM-5.4 tiny dummy-weight kernel smoke test on one GB10 worker, with a MemAvailable watchdog.
# usage: smoke.sh <tag> [extra vllm args...]
TAG=$1; shift
LOG=~/glm54-smoke-$TAG.log
docker rm -f glm54smoke >/dev/null 2>&1
sync; sudo -n sh -c "echo 3 > /proc/sys/vm/drop_caches"
echo "start $(date +%T) memavail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)G args: $*" > $LOG
docker run -d --name glm54smoke --gpus all --ipc host --network host \
  -v ${MODEL:-$HOME/glm54-tiny}:/model:ro -e HF_HUB_OFFLINE=1 -e VLLM_LOGGING_LEVEL=INFO \
  --entrypoint vllm ${IMAGE:-vllm/vllm-openai:glm54-arm64-cu132} serve /model \
  --load-format dummy --served-model-name tiny --port 8199 --host 127.0.0.1 \
  --tensor-parallel-size 1 --gpu-memory-utilization ${GMU:-0.03} --max-model-len 8192 \
  --max-num-seqs 2 --max-num-batched-tokens 2048 --limit-mm-per-prompt '{"image":0,"video":0}' \
  --trust-remote-code "$@" >/dev/null
# watchdog + wait
for i in $(seq 1 180); do
  m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$m" -lt 3 ]; then echo "WATCHDOG memavail=${m}G -> kill" >> $LOG; docker logs glm54smoke > ~/glm54-smoke-$TAG.vllm.log 2>&1; docker rm -f glm54smoke >/dev/null; break; fi
  st=$(docker inspect -f '{{.State.Running}}' glm54smoke 2>/dev/null)
  [ "$st" != "true" ] && { echo "container exited" >> $LOG; break; }
  curl -sf -o /dev/null 127.0.0.1:8199/health && { echo "READY $(date +%T) memavail=${m}G" >> $LOG; break; }
  sleep 5
done
docker logs glm54smoke > ~/glm54-smoke-$TAG.vllm.log 2>&1 || true
if grep -q READY $LOG; then
  for p in "[100,200,300,400,500]" "[7,8,9,10,11,12,13,14]"; do
    curl -s 127.0.0.1:8199/v1/completions -H 'Content-Type: application/json' \
     -d "{\"model\":\"tiny\",\"prompt\":$p,\"max_tokens\":64,\"temperature\":0}" | python3 -c "import json,sys;d=json.load(sys.stdin);print('GEN ok tokens',d['usage']['completion_tokens'])" >> $LOG 2>&1 || echo "GEN FAIL" >> $LOG
  done
  # long prompt > swa window and > index_topk to exercise sparse paths
  python3 -c "print(' '.join(f'w{i}' for i in range(3000)))" > /tmp/long.txt
  python3 - >> $LOG 2>&1 <<'PY'
import json,urllib.request
import random; random.seed(1); p=[random.randrange(1,16000) for _ in range(3000)]
r=urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8199/v1/completions',json.dumps({"model":"tiny","prompt":p,"max_tokens":200,"temperature":0}).encode(),{'Content-Type':'application/json'}),timeout=300)
d=json.load(r);print('LONG ok prompt',d['usage']['prompt_tokens'],'gen',d['usage']['completion_tokens'])
PY
  docker logs glm54smoke > ~/glm54-smoke-$TAG.vllm.log 2>&1
fi
echo "end $(date +%T) memavail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)G" >> $LOG
docker rm -f glm54smoke >/dev/null 2>&1
echo DONE >> $LOG
