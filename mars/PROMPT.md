# PROMPT — raft-mars 构建与验证完整提示词

> 完整版提示词与约束（README「提示词」节为精简入口）。面向 AI agent：在 Mars HTHPCC
> 真机环境构建并验证 raft-mars（RAPIDS raft 26.12.00 → Mars HTHPCC 移植）。

## 约束（先于一切步骤）

1. **真机纪律**：所有编译/运行在 Mars HTHPCC 真机环境（SDK `/opt/hpcc` + cu-bridge
   `$HOME/fa-cudir`）；本地只做源码编辑/文档/git/轻量静态检查。
2. **CPU 限核**：构建 `taskset -c 0-7 nice -n 10` + `-j 4~6`（机器共享，禁满载）。
3. **GPU 排队**：GPU 测试前 `ht-smi` 查 Process 段；外部负载存在 → 60s 轮询排队
   严禁抢卡；GPU 测试一律 `~/gpu-run.sh`（`-g 1` 最多 2 并行）+ `timeout -t` 防假死；
   测试毕按 PID 释放（**禁 pkill -f**）+ 复核 no process found。
4. **隔离 venv**：`~/venv-raft`（严禁污染其他 venv）；依赖离线安装
   （`pip install --no-index --find-links <wheelhouse>`）。
5. **长任务 detached**：构建 `nohup setsid` + 独立轮询；单条命令 <280s。
6. **状态落盘**：频繁中断风险——每个阶段完成即写进度文件（断点可续跑）。

## 步骤

### 1. 环境检测

```bash
ht-smi | tail -12                      # GPU 空闲确认（Process 段）
ls /opt/hpcc/bin/htcc /opt/hpcc/lib64  # SDK 在位
ls $HOME/fa-cudir/bin/nvcc             # cu-bridge 在位
g++ --version                          # C++20（GCC ≥ 10）
python3.12 --version
```

任一缺失 → 报告并停止（失败即止）。

### 2. 获取源码

```bash
git clone --branch v26.12.00 https://github.com/mzyuan-metax/raft-mars.git
cd raft-mars
```

### 3. 前置依赖（离线 wheelhouse）

```bash
python3.12 -m venv ~/venv-raft
bash mars/scripts/install_deps.sh          # rmm-mars wheel + cython/numpy/pytest（+cupy-mars 测试依赖）
```

依赖清单与精确版本：[mars/DEPS.md](DEPS.md)。

### 4. 构建（真机，CPU 限核）

```bash
# 工作区布局：~/raft-mars-work/{src,cccl-staged,build,dist}
#   src/ = 本仓 cpp/ + python/ 树（同步或软链）；cccl-staged/ = CCCL 3.6 staged + 墙补丁
taskset -c 0-7 nice -n 10 bash -c '
  bash mars/scripts/apply_mars_patches.sh    # 17 项手术（幂等；逐项 MARS-PATCH-Sn 标记）
  JOBS=5 bash mars/scripts/build_raft.sh     # 生成头 → libraft.so → pylibraft 7 扩展 → wheel
'
ls dist/raft-26.12.00+raft26.12.00_hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
```

预期：`BUILD_EXIT:0`；libraft.so ~5.96MB；wheel ~2.77MB。

### 5. 安装

```bash
~/venv-raft/bin/pip install --no-index --no-deps dist/raft-26.12.00+*.whl
~/venv-raft/bin/python -c "import libraft, pylibraft; print('import OK')"
```

### 6. 验证（GPU 排队 + 三阶段）

```bash
~/gpu-run.sh -g 1 -t 600 bash -c 'cd ~/raft-mars-work && bash mars/tests/gpu_phase_raft.sh'
```

三阶段（gpu_phase_raft.sh）：
- **A**：C++ 数值 harness（`test_raft_prims`——linalg/stats/random 原语 vs CPU 参考；预期 9/9）
- **B**：`verify_raft.py` 双轨（rmat/device_ndarray/Handle/Stream/eigsh 数值对拍；
  预期 10 PASS + 1 FAIL=svds 诚实缺口，见 AGENTS.md §7#1）
- **C**：上游 pytest 套件（预期 53 passed；test_sparse/test_doctests 因 scipy+svds 墙
  诚实门控排除）

### 7. 报告

逐项报告：环境检测 / 依赖安装 / 构建产物（大小+sha256）/ 安装探针 / 三阶段通过数 /
stderr HCR 扫描结果（预期零命中）。任何步骤失败 → 保留日志、报告、停止。

## 已知边界（验证时预期行为，非缺陷）

- `svds`（randomized/lanczos）FAIL = hcsparseSpMM transa=T 平台墙（AGENTS.md §7#1）；
  `eigsh` 必须 PASS（对称 NN 路径）。
- pytest test_sparse/test_doctests 收集排除 = scipy 离线不可得 + svds 墙（诚实门控）。
- stderr 出现 raft cuSparse 错误报告文本（svds FAIL 时）属预期错误报告——非 HCR 设备
  trap（HCR/ht_trap/xnack 才是设备异常信号）。
