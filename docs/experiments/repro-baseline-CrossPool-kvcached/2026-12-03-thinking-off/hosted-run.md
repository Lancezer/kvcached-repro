# Hosted 正式运行

远端 `inspur-gpu-12` 的运行目录为 `~/experiments/kvcached/repro/thinking-off-hosted-20261212/`。原输入池在 `~/experiments/datasets/sharegpt/derived/thinking-off-192ab218-seed20261212/pool/`。

## 准备正式配置

已有的正式 runtime 可继续使用，只要 `formal.toml` 中的启动脚本和模型路径、`run_xbench.py`、overlay 及 `formal-pairs.json` 在执行机上可用。重建时，使用已安装 xbench 依赖和 `tomli_w` 的 Python，传入待使用的 SGLang Python。生成的 runtime 包含正式 catalog、私有 xbench overlay 和 MPS 配对负载摘要。

```bash
cd ~/experiments/kvcached/repro/thinking-off-hosted-20261212
crosspool="$HOME/tools/xbench/CrossPool"
pool="$HOME/experiments/datasets/sharegpt/derived/thinking-off-192ab218-seed20261212/pool"
"$crosspool/.venv/bin/python" src/prepare_experiment.py "$pool" config/runtime-formal \
  --crosspool "$crosspool" --server-python "${SGLANG_PYTHON:?填写 SGLang 环境的 Python 路径}"
```

## 启动正式批次

收到正式启动指令后，在远端按逻辑 GPU0 至 GPU4 传入物理 GPU UUID。

```bash
cd ~/experiments/kvcached/repro/thinking-off-hosted-20261212
"$HOME/tools/xbench/CrossPool/.venv/bin/python" src/run_experiment.py formal \
  --runtime config/runtime-formal --output "runs/formal-$(date +%Y%m%d-%H%M%S)" \
  --gpus GPU_UUID_0 GPU_UUID_1 GPU_UUID_2 GPU_UUID_3 GPU_UUID_4
```

24 组串行，每组到达窗 600 秒。运行结果与冻结的配对摘要核对。配置或关键证据无效的组最多复跑一次，第二次仍无效记为缺测。已有的 2/4 备用页和 0.98 显存利用率 runtime 位于 `config/runtime-watermarks-2-4-util98/`，可通过 `--runtime` 指定。

中断后沿用原 runtime、原 GPU 顺序和原输出目录，追加 `--resume`。恢复时使用首次启动得到的实际目录名。驱动清理中断的 attempt，再从该组的完整 case 开始。

## 显存采样

`capture/pools/*.jsonl` 随各 scheduler 循环采样，目标间隔约 1 秒，记录 PyTorch allocator 已分配和已保留字节数，以及 kvcached 的在用、备用和总物理映射量。`capture/samples.jsonl` 同时记录各卡显存及驱动上报的计算进程显存。进程按 PID、GPU UUID 和时间戳关联。SGLang 的权重加载信息见服务日志，容量信息见 `launch/*.server-info.json`。

`reserved_bytes` 包含 `allocated_bytes`，两者之差是 PyTorch allocator 内的已保留未分配空间。PyTorch allocator 计数和 kvcached 映射量应先分开看；逐进程显存口径也可能在 MPS 开启时只显示 server 聚合值。NCCL、CUDA context 与部分算子工作区没有独立的逐项计数，差额按未归因显存保留。
