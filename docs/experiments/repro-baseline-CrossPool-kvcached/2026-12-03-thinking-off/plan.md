# 五卡三模型混部实验计划（关闭深度思考）

> 最后编辑时间： 2026-12-03 17:00:00

## 1. 实验目标与总体设计

本轮使用新版 xbench 测量关闭深度思考条件下，kvcached 在五卡三模型混部中的生成延迟、吞吐、排队和 KV 占用，并比较 CUDA MPS 开关的影响。Qwen 和 GLM 全程显式关闭深度思考。DP attention、CP、KV layout、回收阈值和思考开关的消融留待独立实验。

| 实验因素 | 取值 |
| :--- | :--- |
| 单模型名义到达率 | 0.2、0.5、0.8、1.0 req/s |
| 三模型合计名义到达率 | 0.6、1.5、2.4、3.0 req/s |
| CUDA MPS | 关、开 |
| 负载 seed | `20261213`、`20261214`、`20261215` |

共 **4 × 2 × 3 = 24 次正式测量**。同一到达率和 seed 的两个 MPS 条件相邻运行，复用冻结后的 prompt、请求 ID、计划到达时刻及预热序列。首对按 MPS 关 → 开执行，后续配对交替先后顺序。发压窗合计 4 小时、20 卡时，模型启动、预热和排空另计。

## 2. 硬件拓扑与服务部署

### 2.1 逻辑五卡放置

沿用五张 A100 40 GB、NVLink 互联的混部格局。表中 GPU 编号均为逻辑编号。执行机、物理 GPU 和 UUID 映射由用户在安排用卡时指定。配对运行使用同一映射。

| 模型 | 逻辑 GPU | TP / DP | DP attention | Rank |
| :--- | :--- | :---: | :---: | :---: |
| `Qwen3-30B-A3B` | GPU0、GPU1、GPU2、GPU3 | 4 / 1 | 关 | 4 |
| `GLM-4.7-Flash` | GPU1、GPU2、GPU3、GPU4 | 4 / 4 | 开 | 4 |
| `DeepSeek-V2-Lite-Chat` | GPU0、GPU4 | 2 / 2 | 开 | 2 |

CP、PP 均为 1，EP 沿用已验收配置。每卡共置两个 rank，权重与请求 KV 同卡，prefill 和 decode 使用同一服务。GLM 和 DeepSeek 走 SGLang 默认 DP 路由，记录实际负载均衡策略和副本分布。

### 2.2 启动顺序、MPS 与网络

* 每组重新启动三个服务，顺序固定为 **Qwen → GLM → DeepSeek**，前一个服务就绪后再启动下一个。关闭 SGLang 自带的推理预热，由 xbench 完成预热。
* MPS 开态使用实验私有的运行目录，先启动 MPS server，再启动三个模型服务，核验 10 个 rank 实际接入。关态核验实验进程未接入 MPS。线程比例及 pinned-memory 限制维持默认并留档。
* xbench 分配 HTTP 端口。运行配置为各模型指定 NCCL 端口，并为 GLM 和 DeepSeek 指定互不重叠的 DP 内部端口段。加载权重前检查内部 TCP 端口能否绑定并完成回环消息往返。实际端口与检查结果随 attempt 的启动记录归档。
* 沿用 `SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0` 和 `--disable-custom-all-reduce`。记录 GPU UUID、NVLink 拓扑、CPU affinity、NUMA、时钟及功耗配置，保持执行机现有策略。
* xbench 的整组启动预算为 1800 秒。每组结束后核对服务、MPS 和 GPU 资源释放，再推进下一组。

## 3. SGLang 与 kvcached 参数

### 3.1 SGLang 执行参数

| 项目 | 本轮配置 |
| :--- | :--- |
| 软件与模型 | 使用冻结的 SGLang、新版 xbench、kvcached 构建和模型资产。正式批次固定同一套环境，具体版本与资产标识写入配置清单 |
| 权重、KV 精度 | `--dtype bfloat16`，沿用权重原有量化配置，`kv_cache_dtype=auto` |
| Backend | 沿用各模型已验收的 attention、prefill、decode、MoE runner、通信与采样 backend，记录实际解析值 |
| CUDA Graph 和调度重叠 | 关闭 CUDA Graph。编译和 overlap scheduling 沿用已验收配置 |
| Prefill | `--chunked-prefill-size 1024`、`--max-prefill-tokens 8192`。按模型记录 DP attention 调整后的实际分块大小。动态分块、混合分块和 prefill 延迟器沿用已验收配置 |
| 并发与队列 | `--max-running-requests 128`、`fcfs`。等待队列上限、调度保守度和 retract 策略沿用原配置，保持原有优先级和抢占行为 |
| 上下文与容量 | `--context-length 8192`，`max_total_tokens` 和显存预算由运行时自动推导，按模型和 rank 保存实际值 |
| 缓存与状态池 | 关闭 Radix 跨请求前缀缓存、HiCache、CPU offload 和外部 KV 存储。GLM 的 Mamba/SSM 大小与 dtype 沿用自动配置，与 full-attention KV 分别记录 |
| 其他功能 | 推测解码、确定性算子模式、LoRA 和约束生成维持已验收设置。保留 tokenizer、detokenizer worker 数和引擎 watchdog 的实际值 |
| 输出与日志 | `stream_interval=1`，开启完整 JSON 请求日志和 `/metrics`，保留请求 ID |

### 3.2 kvcached 参数

| 参数或策略 | 本轮配置 |
| :--- | :--- |
| 物理增长保护线 | 正式重启批次采用 `KVCACHED_GPU_UTILIZATION=0.98`，保留约 2% 的整卡显存 |
| 预分配 | `KVCACHED_PAGE_PREALLOC_ENABLED=true` |
| 备用页 | 正式重启批次恢复 `KVCACHED_MIN_RESERVED_PAGES=2`、`KVCACHED_MAX_RESERVED_PAGES=4`，三模型一致。此前 0.95 下的 2/4 与 1/2 批次记录单独保留 |
| KV layout | `KVCACHED_CONTIGUOUS_LAYOUT=true` |
| 物理页几何 | `KVCACHED_PAGE_SIZE_MB` 沿用默认与按池几何选取。保存实际页大小、层数、buffer 数及页束字节数 |
| 弹性容量与回收 | 自动显存预算，沿用短负载的实例优先级和回收行为。本轮不新增逐实例配额、回收水位或外部 `trim` / `resize` 操作 |
| 前缀保留参数 | `KVCACHED_MAX_CACHED_TOKENS`、`KVCACHED_MAX_CACHED_BLOCKS` 采用版本默认，跨请求前缀缓存关闭 |
| TP 协调 | 保留已验收的跨 rank 分配、回收路径。`KVCACHED_IPC_TIMEOUT` 采用已验收版本的默认值，生效值随配置归档 |
| 进程身份 | 启用 kvcached 与自动补丁。每模型、每 attempt 使用独立 IPC 名称，按 rank 核验池状态 |
| 日志与检查 | `KVCACHED_LOG_LEVEL=INFO`、`KVCACHED_SANITY_CHECK=false`，正式运行保持统一的采集开销 |

## 4. 全量数据重建与关闭思考

### 4.1 数据来源、清洗和冻结

使用全量 `ShareGPT_V3_unfiltered_cleaned_split.json`，修订为 `192ab2185289094fc556ec8ce5ce1e8e587154ca`，源文件 SHA-256 为 `35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4`。数据 seed 为 `20261212`。

1. 按会话还原分片顺序，对内容完全一致的重叠去重，剔除缺少起点、存在缺口或冲突的会话。
2. 从会话首条起保留连续、完整的问答对，在第一个非法角色或空白消息处截断。按原文保留正文及空白字符。
3. 对候选轮次构造结构化 `messages`。此前最近两轮完整问答分别写作 `user`、`assistant`，当前问题作为最后一条 `user`，当前问题的参考回答留作溯源。沿用原历史正文及角色顺序。
4. Qwen、GLM、DeepSeek 分别使用各自的原生 Chat 模板和实际 tokenizer，离线渲染并生成最终 token IDs。启用 `add_generation_prompt`。**Qwen 和 GLM 显式设置 `enable_thinking=false`**，DeepSeek 使用其原生模板并沿用原生成策略。
5. 以各模型的实际模板输入长度取三模型交集。模型上下文配置为 8192，离线按服务静态总长上限 8190 筛选，即 `输入 token + 1024 ≤ 8190`。预热前按服务实际容量再次检查请求。按稳定标识排序后，每个合格会话等权选一轮。冻结会话与轮次映射、三模型的可读模板文本、最终 token IDs 和内容哈希。
6. 从新输入池构建正式 trace。三模型分别按负载 seed 独立有放回抽样并生成泊松到达计划。同一到达率和 seed 的两种 MPS 状态复用同一份资产。保存清洗统计、各模型输入长度分布和文件哈希。

### 4.2 请求和生成参数

继续使用 **`/v1/completions`**，把离线生成的完整 token ID 数组作为 `prompt` 发送。预热与正式请求使用同一构造路径。正式输出上限为 **1024 token**，`temperature=0`，尊重 EOS，其余采样参数使用 xbench 请求配置和 SGLang 默认值。自然结束与达到输出上限均记为成功。启用 SSE 连续 usage，客户端 `max_inflight=128`，按原调度处理积压。

## 5. 预热、正式发压与排空

1. 三模型就绪后，**跨模型并行、模型内串行**预热。每模型固定两条输入，先选取其实际模板 token 长度接近 P25 的样本，再选接近 P50 的样本。单条最多输出 **32 token**，尊重 EOS。
2. 三个模型同时发各自第一条，某模型第一条结束后立即发它的第二条。每对固定预热输入和模型内顺序，记录实际发送时刻和生成结果。显存按时间戳与采样记录关联。全部六条成功结束后开始正式计时。
3. 在 600 秒到达窗内按冻结计划发压。窗口结束后停止新到达，继续发送已排队请求并等待全部终态。正式请求采用无客户端 HTTP 超时、无全局排空截止的配置，单条请求失败后继续执行剩余计划。
4. 排空后保持服务存活 **3 秒**，完成尾部采样并关闭服务，核验资源释放。

## 6. 原始产物、采样与统计

### 6.1 原始归档

按 `run / case / attempt` 保存配置及资产哈希、启动命令、服务日志、预热和测量记录。按 `request_id` 关联下列数据：

* 可读原始消息、目标模型模板渲染后的可读文本、实际发送的完整 JSON 请求体。请求体保留完整 token IDs 和生成参数。
* xbench 计划到达、入队、HTTP 开始、首次正输出 token、结束时刻，以及 SSE usage、结束原因、HTTP 状态和结果。
* SGLang JSON 日志中的完整输出文本及相应元数据。失败请求保留已采到的日志。客户端判定成功的请求若缺少完整输出或 token 数不一致，该 attempt 判为无效。

脚本自动记录执行机、逻辑卡到物理卡的映射、GPU 拓扑、CPU 信息及 catalog 哈希。输入池 manifest 记录 tokenizer 文件和模板哈希。各 attempt 保存命令、端口检查、IPC 名称、MPS 目录、服务日志、`/server_info` 和池快照。软件构建、CUDA 版本及权重修订由执行人另行登记。

### 6.2 资源时序

目标间隔为 **1 秒**，采集逐 GPU 状态和各服务原始 `/metrics`、`/v1/loads`。逐 rank 的 kvcached 池、操作计数和 PyTorch allocator 采样由 scheduler 循环触发，间隔随循环进度变化。阶段边界由加载前快照、就绪记录、阶段事件和 xbench 测量时间戳共同确定。按模型、GPU UUID、rank 和 pool 对齐 xbench 测量时钟。

启动时核对全部 10 个 rank，并通过初始 `/v1/loads` 核对 GLM 4 个、DeepSeek 2 个可区分的 DP 副本。运行期间归档队列采样供分析。KV 物理映射、备用量、逻辑容量和 SGLang token 槽计量分别保存，峰值按采样峰值报告。

### 6.3 有效性与统计口径

请求失败保留在有效运行的失败率中。配置或负载错误、服务启动或预热失败及关键证据缺失会使 attempt 无效。每组最多累计两次无效 attempt，之后记缺测。中断单独记录，恢复时使用原输出目录，从整个 case 重新执行。

下列指标在运行后分析，当前批次脚本只归档原始证据和有效性结果。沿用[基线计划的统计口径](../2026-11-20-formal-first-try/plan.md#6-指标定义与统计分析口径)。分模型、分 seed 统计到达质量、成功率、TTFT、端到端延迟、ITL/TBT、吞吐、队列、显存及 KV 占用。发压窗与排空分列，同档同 seed 比较 MPS 开关，跨三个 seed 汇总中位数与范围。

## 7. 正式启动条件

1. 按用户指定的执行机与物理 GPU 映射冻结运行配置，从重建后的输入池生成正式 catalog 和 MPS 配对负载摘要。
2. 收到用户的正式启动指令后，运行 24 次正式测量。每组保留预热、rank、DP 队列、MPS 接入和清理记录。
