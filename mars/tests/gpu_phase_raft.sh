#!/bin/bash
# gpu_phase_raft.sh — raft-mars GPU 验证阶段（真机；排队纪律：60s 轮询等空闲）
# 阶段：A=C++ 数值 harness；B=verify_raft.py 双轨；C=pylibraft 上游 pytest。
# 全部经 ~/gpu-run.sh 排队 + timeout 防假死；HPCC_VISIBLE_DEVICES=1（GPU1）。
set -u
W=$HOME/raft-mars-work
VENV=$HOME/venv-raft
SP=$($VENV/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
export LD_LIBRARY_PATH=$W/build:$SP/rmm:/opt/hpcc/lib64:/opt/hpcc/lib:/opt/hpcc/ompi/lib
export HPCC_VISIBLE_DEVICES=1
cd $W

log() { echo "[$(date +%H:%M:%S)] $*"; }

# ---- 排队：等 GPU 全空（外部负载存在→严禁抢卡）----
log "polling for GPU free (60s interval, max 90min)..."
for i in $(seq 1 90); do
  PROC=$(ht-smi 2>/dev/null | sed -n '/Process:/,/End of Log/p' | grep -cE "^\| *[01] +[0-9]+")
  if [ "$PROC" -eq 0 ]; then
    log "GPU free after $((i-1)) min — proceeding"
    break
  fi
  log "GPU busy ($PROC proc) — waiting ($i/90)"
  sleep 60
done
PROC=$(ht-smi 2>/dev/null | sed -n '/Process:/,/End of Log/p' | grep -cE "^\| *[01] +[0-9]+")
if [ "$PROC" -ne 0 ]; then
  log "GPU still busy after 90min — aborting (retry later)"
  exit 2
fi

# ---- Phase A: C++ 数值 harness ----
log "Phase A: test_raft_prims"
~/gpu-run.sh -g 1 -t 300 bash -c "cd $W && ./test_raft_prims" > logs/gpu_phaseA.log 2>&1
log "Phase A rc=$?"
tail -3 logs/gpu_phaseA.log

# ---- Phase B: verify_raft.py 双轨 ----
log "Phase B: verify_raft.py"
~/gpu-run.sh -g 1 -t 600 bash -c "cd $W && $VENV/bin/python verify_raft.py" > logs/gpu_phaseB.log 2>&1
log "Phase B rc=$?"
tail -3 logs/gpu_phaseB.log

# ---- Phase C: pylibraft 上游 pytest ----
log "Phase C: upstream pytest"
mkdir -p $W/pytest-run
cp -a $W/src/python/pylibraft/pylibraft/tests/. $W/pytest-run/ 2>/dev/null
# scipy 依赖测试文件（无 scipy wheel 时收集失败——诚实门控）
SCIPY_MISSING=1
$VENV/bin/python -c "import scipy" 2>/dev/null && SCIPY_MISSING=0
IG=""
[ "$SCIPY_MISSING" -eq 1 ] && IG="--ignore=$W/pytest-run/test_sparse.py --ignore=$W/pytest-run/test_doctests.py"
~/gpu-run.sh -g 1 -t 900 bash -c "cd $W/pytest-run && $VENV/bin/python -m pytest -q $IG --no-header 2>&1 | tail -40" > logs/gpu_phaseC.log 2>&1
log "Phase C rc=$?"
tail -8 logs/gpu_phaseC.log

# ---- 闭环复核 ----
sleep 5
log "GPU closure check:"
ht-smi 2>/dev/null | tail -8
log "gpu_phase_raft done"