# ToshLLM 上游对比分析：Strata / vLLM / SGLang / llama.cpp

> 分析日期：2026-12-18
> 对比对象：`jeo-ch/Strata`（eb6613f，Niko1221/Strata v0.2.34 / 引擎 0.1.84 的同步镜像）、
> `jeo-ch/vllm`（3555160ad，2026-12-18，与上游同步）、`jeo-ch/sglang`（2f0861ab7，2026-12-16，与上游同步）、
> `jeo-ch/llama.cpp`（752103e95，2026-12-18，与上游同步）
> 本项目基线：`main` @ 983ce0c（v0.89.0 合并后），引擎固定点 309dc3403（0.89.0 引入）

---

## 1. 可行性判断（结论先行）

**"接近或达到 Strata / SGLang 水平"必须按维度拆解，不能整体对标：**

| 维度 | 判断 | 依据 |
|---|---|---|
| 生态定位 | **不可也不需对标** | Strata 是新引擎+多后端（CUDA/HIP/SYCL/Metal-AppleSilicon）+模型包分发的产品；ToshLLM 是 Intel Mac + AMD GCN 利基的原生应用+补丁化 llama.cpp。Strata 的 Metal 只支持 Apple Silicon，**不覆盖 ToshLLM 的硬件利基**（Polaris/GCN wave64 仍是 ToshLLM 独有价值） |
| 引擎能力 | **可渐进借鉴，不可整体移植** | Strata 引擎是独立 C++ 代码库（部分转录 ggml i-quant kernel），无法搬入 llama.cpp 补丁体系；但其机制（槽位路由、prompt lookup、批量 MTP 验证、自适应专家层）中相当一部分可经 llama.cpp 补丁或参数暴露落地 |
| 调度机制 | **大部分可借鉴** | vLLM/SGLang 的调度思想（chunked-prefill token 预算、前缀缓存、准入控制）Strata 已吸收并公开致谢（Perence、vLLM）；llama.cpp 上游自身也在走这条路（#32358 跨槽共享前缀、#34318 --moe-cache-fit） |
| 工程成熟度 | **短期可达** | Strata 的核心优势是流程文化：测量优先、opt-in 默认、单一检查门禁、奇偶校验测试、能力矩阵生成。这些与代码库规模无关，ToshLLM 现在就能学 |

**总判断**：高收益、低风险的改进集中在「工程成熟度」与「已有引擎能力的暴露/编排」两层，本周期即可落实；引擎深层机制（自适应专家层、KV 流式化）收益大但属周级~月级补丁工程，应按路线图推进。

---

## 2. 本项目现状盘点

### 2.1 架构

- **应用层**：SwiftUI 原生 app（macOS 14+，x86_64），零第三方 Swift 依赖。
- **引擎层**：补丁化 llama.cpp（`llama-server`）+ whisper.cpp + stable-diffusion.cpp，经 `scripts/build-engines.sh` 构建。
- **补丁面**（`patches/llama/`，官方 84 个 + 本地独有 7 个）：
  - metal 32（wave64、turbo KV、mat-vec 对齐、FA AMD……）
  - server 20（chat/工具调用、MCP agent、安全系列 0050-0054、槽位前缀 0038/0039/0073……）
  - moe 10（Dynamic MoE 0020、host cache 0021、专家预取 0019、auto plan、fused gate-up 0084……）
  - spec 2（MTP 0028/0040）、core 8、mgpu 4、model 4、quant 3、ui 6、train 1
- **已暴露的引擎能力**：`--cache-reuse 256`、`--parallel N`（默认 1）、`--kv-unified`、`--slot-save-path`（会话 KV 落盘）、MTP/DFlash 投机解码（含 draft KV q8_0）、paged-attention 标志（`--page-size`/`--max-pages`/`--prefix-cache` 经 TOSH_* 环境变量）、TOSH_AUTO 内存计划预览、router 模式（按模型计划）。

### 2.2 引擎版本状态（重要运维发现）

| 项 | 提交 | 说明 |
|---|---|---|
| 当前固定点 | `309dc3403`（12-07，0.89.0 引入） | Qwen 4 支持所在 |
| 本地 vendor 构建 | `d812350`（**10-15 构建**，带补丁的脏工作区） | **早于固定点约 2 个月**：0.89.0 的引擎侧能力（Qwen 4 等）在本机尚未生效，需重跑 `build-engines.sh` |
| llama.cpp 分支 HEAD | `752103e9`（12-18） | 领先固定点 **100+ 提交** |

本地独有的 7 个补丁（`0135-metal-clear-new-buffers`、`0125-turbo3-4mag-auto-select`、server 0130-0134）从未针对新固定点验证；其中 0135 的官方新版已被上游移入 `reference/pending/0071-metal-clear-new-buffers.patch`（默认翻转为由 opt-in），本地仍是旧版默认开启——重建引擎前需逐一确认。编号变更：这 6 个补丁原为 0071、0050-0054，2026-12-22 重编号为 0130-0135 以消除与上游编号的冲突（上游在 0.88.0 合并后占用了同号）。

### 2.3 休眠脚手架（工程债务）

此前 P1/P2 轮次（2026-09）加入的 5 个模块**没有任何生产调用点**，仅被 `Tests/OptimizationModuleTests.swift` 引用：

| 文件 | 行数 | 状态 |
|---|---|---|
| `Sources/Servers/ContinuousBatchScheduler.swift` | 432 | 无调用点；`tokenUsage` 恒为 nil（注释自认"would be populated by the server handler"） |
| `Sources/Servers/ChunkedPrefillManager.swift` | 349 | 无调用点；文本块+重叠 token 模型与引擎真实 chunked prefill 无关联 |
| `Sources/Servers/PrefixCache.swift` | 348 | 无调用点；引擎侧已有 `--cache-reuse`/`--prefix-cache` |
| `Sources/Servers/RequestTracer.swift` | 409 | 无调用点 |
| `Sources/Servers/AsyncPipeline.swift` | 387 | 无调用点 |

实际生效的是同轮次写入 `Server.swift` 的参数/环境变量（faAmd、cacheTypeK/V、paged attention 标志）。**这正是 Strata 工程文化明确避免的反模式**（"默认路径与上一版字节一致"、每个开关都有测量），也误导后续维护者以为 app 层在做调度。

### 2.4 已有的成熟能力（对标时无需重复建设）

- 测量文化：官方 CHANGELOG 每行带硬件/版本/t-s 数据；`Benchmarks`（llama-bench 解析、真实负载、中位数）、`NeedleTest`、带签名的 `BenchmarkSharing`。
- 安全：本轮（12-18 前）已加固下载名/主机匹配/重定向/沙箱导航/更新源。
- 聊天健壮性：0.89.0 合入的推理预算封顶、空回答单次收尾、上下文计量增量、错误横幅清理。
- 遥测：IOKit VRAM 轮询、spec-decode 接受率、引擎日志头（fa/ngl/ctx/cache）。

---

## 3. Strata 研读提炼

### 3.1 架构设计

**三部分**：桌面 app（Tauri+Node host+Web UI）、终端 `strata` CLI（agent 主用面）、引擎+服务器（C++ 多后端引擎；Python server 提供 OpenAI/Anthropic 兼容 API）。

**内存分层**（HOW_IT_WORKS/DETAILS）：

- **VRAM**：attention/mixer/router/共享专家/输出头/MTP 草稿层/KV 常驻窗口 + **自适应专家缓存**（按会话学习最热专家，随对话迁移）。"每多 1 GB 显存≈多 700 个专家驻留"。
- **RAM**：全部 24,576 个专家 pinned；**CPU 与 GPU 同时计算**——GPU 算缓存命中的，CPU 就地算未命中的（AVX-512/AVX2 + ggml i-quant kernel）。低 RAM 模式：mapped（SSD 直读）/ resident（只搬 GPU 缺的）/ `--resident-budget-gib N`（按热度排名搬 N GiB）。
- **SSD**：28.8 GB n-gram（PLE）表，每 token 只读几行，绕过 page cache 直读；Linux 文件层有零拷贝、IO 预取（路由预测下一层专家）、page-cache 水位门控（0.55/0.65 滞回）。

**投机解码**：模型自带 MTP 层草稿 ≤3 token，单次 48 层验证平均 2.4-3.2 token/pass；**prompt lookup** 在回复复述上下文时代码草稿 ≤5 token，且"仅在测量的接受率与成本划得来时"启用（代码编辑 +6-11%，其他文本不变）；草稿验证方式与 MTP 相同→输出一致。DFlash2 调优草稿器 + Q4_0 选择器表省 174 MiB。

**Prefill**：块 ≤8192（`--prefill auto` 选"能让 PCIe 流式环保持满"的最大块）；下一层专家经 PCIe 流式传输与当前层 attention 重叠。

**KV 缓存**：int8 默认；`q4_0`（Hadamard 旋转，长文档 ppl +8-12%）；`k8v4`（KV -23%，prompt -2-5%）；`--kv-streaming`（KV 全在 RAM，VRAM 只留 `--kv-resident 32768` 热窗，13.7 KB/token RAM）；`--kv-grow`（VMM 后端，按请求实际到达的 cell 占 VRAM，≤24 GB 卡 + ≥128K 上下文划算）；KV 预取与计算重叠（32K prefill -5.3%）。

### 3.2 调度机制（BATCHING.md，全部带测量）

- **默认单请求**；`--batch N`（2-8，层分割 HIP 构建至 16）后 N 个会话同窗解码：dense 权重/共享专家/头/公共路由专家每窗只读一次。
- **槽位即会话缓存**：完成的槽位保留 prompt+答案+末轮边界 checkpoint；下一轮回到原槽位拷回状态（50-60 ms）而非重读历史。
- **槽位路由**：延续型请求回原槽；不延续的短请求（<2048 token，如标题/安全审查）进空槽或 LRU 槽；槽 0 保留"≥2048 token 且 10 分钟内用过"的会话。实测（RTX A4000，双聊天+新会话交替）：首 token 2.2-2.4s→0.17-0.22s（2.5K token）、7.4-7.8s→0.41-0.70s（8.7K）；整载重读 prompt token 45.5K→19.4K，首 token 总和 38-40s→18s。
- **BYIELD 协作抢占**：等待中短请求（<长请求一半）触发；长读在块边界停下、已读部分入槽、短请求准入、长请求随后从槽位续读（每请求至多 2 次）。
- **prefill 块间解码**：每个 prefill 块（2048-8192）之后槽位解码"块耗时 × DECODE_SHARE(0.5)"时长——长 prompt 拖慢他人而非冻结他人。
- **忙时块上限**：`STRATA_BATCH_ITL_TARGET_MS=T` 把借用的 prefill 布局与每块限制到 ~T ms（`T × 实测 tok/s`，256 对齐），仅在有槽位活跃解码时生效。**明确致谢：延迟预算分块沿用 Perence 的 compute+BW 分块与 vLLM 的 chunked-prefill token 预算**。
- **`--batch-mtp`**：每槽每窗验证 1 个 MTP 提案。RTX PRO 5000 实测 2-4 客户端 +31~39%；2×RTX 3080 层分割 89.2 vs 77.3 tok/s（+15.4%，95% bootstrap 区间 +12.5~17.9%）；**反例如实记录**：2×R9700 专家全驻留时 -21.9%（0/5 对更快）——只在专家放不进 VRAM 时划算。
- **`--batch-groups`**：层分割时槽位分组流水过多卡（4×R9700：166 vs 86 tok/s）；auto 默认及其与 batch-mtp/adapt-async 的互斥关系全部写明。
- **Green Contexts**：双向不相交 SM 划分给 prefill（CUDA 12.4+，致谢 Perence）。
- **parallel 推荐政策**：仅当"扣除槽位后专家缓存仍能装下至少一半专家、且槽位占用 ≤ 缓存 1/5、至多 4 槽"才推荐；否则保持 1 并明说代价（12 GB 卡每请求 -11~24%）。"引擎从不拒绝跑不了的数字：日志说明并跑能跑的"。
- **遥测**：`/metrics` 的 `live.slots`（每槽 idle/reading/decoding、token、tok/s）、`/v1/status` 的 `concurrency.serving`。

### 3.3 推理优化（ kernel/内存层 ）

- **EXPDEC**：验证窗路由专家与组激活进共享内存（两次 16B 无 bank conflict 载入替代 9 次散射 4B 载入），逐位等于默认 kernel（`expdec_bench` 校验）；RDNA4 默认开，其他 opt-in。
- **EXCHANGE_ROTATE**：自适应换出时移交 buffer 所有权而非拷贝，同 token、少 ~1.4 GiB page-locked 拷贝。
- **DISJOINT_ADAPT**：多卡时助手卡已持有的专家不再进主卡晋升候选（消除 ~1900-2000 重复槽位；历史测量生成 +15.5%）。
- **`--deterministic`**：消除两类时序依赖（专家落位、验证窗大小），代价 ~3% 解码，logits 逐位一致（`STRATA_LOGITS_DUMP` 验证）；"未测量清单"如实列出（小卡、AMD、Intel、Q2_0）。

### 3.4 工程实践（最值得学的部分）

1. **测量优先**：每个声明带硬件、引擎版本、arm、运行次数、中位数/区间；历史数据明确标注"不是本移植的实测加速"；负结果入档（R9700 batch-mtp -21.9%、780M 上 prefetch+adapt 触发 GPU reset 且"原因未找到"）。
2. **opt-in 默认 + 默认路径字节一致**："A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked."
3. **单一检查门禁**：`python tools/check` 跑全部（py 测试×3 目录、host typecheck/test/build、配置快照、文档检查、CPU CMake preset、有工具链时三后端引擎构建）。教训成文："只跑自己改的目录曾让红色检查溜过数周"。
4. **每优化一文档**：为什么有效/怎么用/验证环境/历史收益/剩余工作（DISJOINT_EXPERT_CACHE、KV_PREFETCH、MESSAGE_BOUNDARY_CACHE、PROMPT_CACHE_TAIL、EXPERTDEC……）。
5. **奇偶校验测试**：`batch_test.py` 验证每槽解码与单跑逐 token 一致；kernel 改动要求逐位相等；`--deterministic` 用 logits dump 验证。
6. **能力矩阵生成**：`tools/capability_table.py` 从 `docs/data/capabilities.json` + release 清单生成文档，列分"Packaged/Supported/Measured"，未测即标 untested，禁止手改。
7. **CI 强制 PR 标题区域标签**（[Engine]/[GUI]/[TUI]/[Benchmark]/[Docs]/[Other]），无标签的 PR 直接红。
8. **社区基准协议**：同日对照运行、写明未测内容（COMMUNITY_BENCHMARKS、BENCHMARK_PROTOCOL、TEST_REQUESTS）。
9. **致谢源思想**：Splash/ninfer/HyperQwen/Perence/vLLM 全部署名；许可证差异显式管理（DFlash2 调优权重保留原始通知）。
10. **面向 AI 的文档**：AGENTS.md/AI_SETUP.md/AI_REFERENCE.md，机器可读的能力与限制。

---

## 4. 其他上游对照

### 4.1 vLLM（3555160ad，12-18，与上游同步）

- 定位：数据中心级引擎（CUDA 为主）。v1 架构：PagedAttention、自动前缀缓存、chunked prefill 默认、优先级调度、抢占、独立 engine core 进程、Prometheus 指标。
- 近期相关：sparse MLA prefill 的 FP8 查询（#72447）、Qwen4Exp MTP 分片跳过（#74647）、split-K **batch-invariant** matmul（#75082，确定性方向）、Rust 前端、EC connector 指标。
- 对 ToshLLM：思想源头而非代码来源——Strata 已把它的 chunked-prefill token 预算与 Perence 的分块法致谢吸收；ToshLLM 可借的是"块预算按延迟目标定"这一规则（见 P1-2/P2 项）。

### 4.2 SGLang（2f0861ab7，12-16，与上游同步）

- 定位：高吞吐服务引擎。RadixAttention（基数树前缀复用）、overlap scheduler（CPU-GPU 零开销重叠）、约束解码、EAGLE/token-tree 投机、PD 分离、缓存感知路由。
- 近期相关：**"其他请求准入时跳过未完成 chunked prefill 的一个 pass"**（调度准入调优，12-16）、融合专家张量单次拷贝装载（MoE 解码 perf）、调度器输出携带每请求时间统计（无需 enable_metrics 的可观测性）、CUDA graph 持久化 + FlashInfer tactics、LiLiCorr GGUF 草稿检查点。
- 对 ToshLLM：RadixAttention 与 ToshLLM 的 `--cache-reuse`/槽位前缀补丁同属"前缀复用"谱系；每请求调度统计与槽位遥测（P3）可对照。

### 4.3 llama.cpp（752103e95，12-18，与上游同步）

领先 ToshLLM 固定点 100+ 提交，其中与 ToshLLM 直接相关：

| 提交 | 内容 | 对 ToshLLM 的意义 |
|---|---|---|
| `7de71dc21` | **server: allow shared-prefix prompt across slots（#32358）** | 跨槽共享前缀——正是 Strata 槽位路由的上游等价物，直接利好聊天+旁路请求场景 |
| `bc90d5510` | app: llama serve 使用 service mode（#34350） | 服务生命周期管理， DaemonManager 可对照 |
| `0c93da0d7` | common: `--moe-cache-fit` 自动选 MoE 缓存参数（#34318） | 与 TOSH_AUTO 内存计划重叠，更新固定点后可对照/合并 |
| `0c4e8c850` | 统一 KV 的 k-pool 预留按流数定尺（#34964） | 多槽 KV 内存效率 |
| `ce045362e` | realtime 文本增量扣留不完整 UTF-8（#34676） | 流式渲染正确性 |
| 多个 | MTP 新模型支持（NemoChonk #35052）、qwen4exp/qwen35moe 合并与修复 | 新模型可用性 |

---

## 5. 关键差距（按影响排序）

1. **引擎新鲜度**：本地构建（10-15）落后固定点（12-07）落后分支 HEAD（12-18）。0.89.0 的引擎卖点（Qwen 4）本机未生效；#32358 跨槽前缀等红利未拿到。
2. **槽位/缓存编排**：单槽默认 + compaction 旁路请求会驱逐聊天 KV（`ChatNative.summarize(prompt:port:)` 与主聊天同端口）；`--cache-reuse 256` 只是缓解。Strata 的"槽位=会话缓存+路由规则"有 10-40 倍首 token 改善的实测。
3. **投机解码谱系不全**：引擎已支持 `--spec-type ngram-simple/ngram-map-k/ngram-map-k4v/ngram-mod/ngram-cache`（本地 10 月构建的 `--help` 已验证），但 app 只暴露 MTP/DFlash。prompt lookup 是"无草稿模型、无额外 VRAM"的解码加速，Strata 实测代码编辑 +6-11%。
4. **自适应专家层**：ToshLLM 是静态 `--n-cpu-moe` + host cache + 预取 + auto plan；Strata 是按会话学习热度的自适应层（含异步换入换出、所有权轮换、RAM 副本跟随）。这是最大的引擎差距，也是最大的补丁工程。
5. **长上下文 KV 扩展**：Strata 有 kv-streaming/kv-grow/k8v4 组合；ToshLLM 有 turbo KV/量化 KV/槽落盘，但无"KV 驻 RAM、VRAM 只留热窗"。Metal 无 CUDA VMM 等价物，移植难度高。
6. **工程成熟度**：休眠脚手架 ~2.3k 行无生产接线；缺单一检查门禁（本周期已补 `check-all.sh`）；引擎补丁改动缺奇偶校验/文本一致测试；能力矩阵靠手写文档；7 个本地独有补丁对新固定点未验证。
7. **可观测性**：Strata 每槽状态/tok/s 进 `/metrics`；ToshLLM 有 VRAM/接受率/日志头，缺槽位级 KV 利用与每请求调度统计。

---

## 6. 优先级排序的优化项

> 字段：参考来源 | 预期收益 | 潜在风险 | 修改范围 | 验证方式

### P0（本周期~2 周，低风险）

**P0-1 引擎固定点更新 + 补丁序列重验证**
- 参考：`jeo-ch/llama.cpp` HEAD 752103e9（#32358 跨槽前缀、#34350 service mode、#34318 --moe-cache-fit、#34964 k-pool 定尺）。
- 预期收益：Qwen 4 引擎能力本机生效；跨槽前缀共享直接改善聊天+旁路请求；MoE 缓存参数自动选择可与 TOSH_AUTO 对照简化。
- 潜在风险：84 个官方补丁已按新固定点重整（冲突面大）；7 个本地独有补丁从未对新固定点验证（0071 官方新版已移入 reference/pending 且默认翻转）；引擎行为变化需基准对照。
- 修改范围：`scripts/build-engines.sh`（固定点）、`patches/**`（变基/取舍）、`vendor/llama.cpp` 重建；不动 Swift 层。
- 验证：`build-engines.sh` 全量构建 → `EngineCheck` 算子测试 → 同日 llama-bench tg/pp 对照（更新前 vs 后）→ needle test → `check-all.sh`。

**P0-2 单一检查门禁 `scripts/check-all.sh`（✅ 本周期已落实）**
- 参考：Strata AGENTS.md「Before a merge run the whole check, not the folder you changed」（`python tools/check`）。
- 预期收益：合并前一次性跑全 6 门禁（build/test/metal/translations/lint/whitespace+冲突标记），分别报告 passed/failed/skipped，杜绝"只跑改动目录"漏检；`--list`/`--only STEP` 支持单项复跑。
- 潜在风险：无（不改任何产品代码路径）。
- 修改范围：`scripts/check-all.sh`（新增，可执行）。
- 验证：本机全量运行——build ✅、test 731/0 失败 ✅、metal 8/8 ✅、translations ✅、lint 295 文件 0 违规 ✅、whitespace ✅。

**P0-3 休眠脚手架处置（决策项）**
- 参考：Strata「opt-in + 默认路径字节一致 + 每项有测量」文化；本项目 2.3 节盘点。
- 预期收益：删除或接线 ~2.3k 行无调用点代码（ContinuousBatchScheduler/ChunkedPrefillManager/PrefixCache/AsyncPipeline/RequestTracer），消除"app 层在调度"的误导；若接线 RequestTracer 到聊天流路径，则获得 Strata 式每请求阶段计时。
- 潜在风险：删除会丢弃此前 P1/P2 轮次的意图（需用户确认）；接线 RequestTracer 触及聊天热路径。
- 修改范围：`Sources/Servers/` 5 文件 + `Tests/OptimizationModuleTests.swift`；接线方案另加 `ChatNative.swift` 流路径。
- 验证：`check-all.sh`；接线方案需新增计时单测。

### P1（2-6 周，中风险，高收益）

**P1-1 暴露 ngram prompt-lookup 投机解码（opt-in，默认关）**
- 参考：Strata HOW_IT_WORKS「prompt lookup drafts up to 5 tokens from the earlier copy… only where its measured acceptance and cost say it pays: code edits 6-11% faster」；本地引擎 `--help` 已验证 `--spec-type ngram-simple`（size-n/size-m/min-hits 参数齐备）。
- 预期收益：代码编辑/引用/重复上下文场景解码提速，无需草稿模型、几乎零额外 VRAM；与 MTP/DFlash 互补（后两者吃 VRAM/RAM，ngram 不吃）。
- 潜在风险：低——默认关；接受率随负载波动（Strata 用测量门控，初期可先手动开关）；引擎同一时刻只接受一个 `--spec-type`，需与 MTP/DFlash 互斥（规则：DFlash > MTP > ngram，ngram 仅在前两者未启用时生效）。
- 修改范围：`ServerSettings`（存储键、arguments 分支、configFileLines 镜像、fromDefaults）、`SpeculativeDecoder.swift`（新增 `NgramDecoder`，注册进 manager）、`SpeculativeControl.swift`（设置行）、`SettingsKeys` + 翻译模板再生成、参数单测（EngineContract/ServerPreflight 模式）。
- 验证：参数单测（启用/互斥/默认关三态）→ `check-all.sh` → 手动对照：代码编辑型 prompt 的 tg 基准（开/关各 3 次取中位）。

**P1-2 槽位保聊天：旁路请求不驱逐主会话**
- 参考：Strata BATCHING.md 槽位路由（实测首 token 2.2-2.4s→0.17-0.22s @2.5K、7.4-7.8s→0.41-0.70s @8.7K；载重 45.5K→19.4K prompt token）；llama.cpp #32358（**不在当前固定点 309dc3403 内**——它 12-17 才合入上游，晚于 12-07 的固定点；需再抬固定点才能获得，届时先重验证补丁序列）。
- 预期收益：compaction 摘要、标题生成等旁路请求不再驱逐聊天 KV；长对话续轮 TTFT 稳定。本项目 `ChatNative.summarize(prompt:port:)` 与主聊天同端口，单槽默认下必然驱逐。
- 潜在风险：每槽 VRAM 成本（Strata 实测 64K 上下文 ~160-164 MiB；GCN 卡需自测）；与 `--kv-unified`/auto plan 的交互；Strata 推荐政策本身有门槛（专家缓存余量 ≥1/2、槽位 ≤1/5 缓存、≤4 槽），不能无脑默认 2。
- 修改范围：**应用层先行**——`ServerDetailView`/设置按 Strata 政策给出 `--parallel 2` 建议与 VRAM 成本提示（只读 UI+文档，零引擎风险）；**引擎层后续**——补丁实现"槽 0 保留 ≥2048 token 且 10 分钟内活跃的会话，短旁路请求进 LRU 槽"。
- 验证：应用层——UI 快照+单测；引擎层——构造"长聊天+compaction+续轮"负载，对照引擎日志的 reused prefix 与 TTFT（Strata 的验证手法：日志须显示大 reused prefix、只读新 token）。

**P1-3 批量 MTP 验证（`--batch-mtp` 等价物）**
- 参考：Strata `--batch-mtp`（+31~39% @2-4 客户端；+15.4% 层分割；**专家全驻留时 -21.9% 的诚实反例**）。
- 预期收益：多会话并发时吞吐显著提升（ToshLLM 已有多服务器/多槽基础）。
- 潜在风险：高——需要引擎调度内核改动（每槽草稿状态、窗口行加倍、VRAM 预算）；与 MTP 采样参数、GCN wave64 路径的交互未知。
- 修改范围：`patches/llama/spec/` + `server/` 新补丁；`ServerSettings` 开关。
- 验证：`batch_test.py` 式逐 token 一致校验 + 多客户端聚合 tg 对照（2/4 客户端）+ 单客户端无回归证明。

### P2（1-3 月，高成本，战略收益）

**P2-1 自适应专家缓存层**
- 参考：Strata `--adapt-every`/`--adapt-async`/`STRATA_RAM_ADAPT`/EXCHANGE_ROTATE/DISJOINT_ADAPT；本项目 moe 补丁 0019-0021/0031-0033/0063/0084（静态计划+host cache+预取）。
- 预期收益：热专家按会话学习驻留，替代静态 `--n-cpu-moe`；MoE 模型在小显存卡上的解码速度上限提高。
- 潜在风险：高——补丁工程量大；引入非确定性（Strata 需配 `--deterministic`）；Metal 内存压力（Strata 记录 780M 上 prefetch+adapt 触发 GPU reset、原因未明——GCN 上需特别谨慎）；与 TOSH_AUTO 计划的兼容。
- 修改范围：`patches/llama/moe/` 新补丁 + `AutoMemoryPlan`/router 模式对接。
- 验证：同日 tg/pp 对照 + ppl/needle 质量门槛 + 显存水位监控 + 长时会话（30 min）稳定性。

**P2-2 长上下文 KV 流式化**
- 参考：Strata `--kv-streaming`/`--kv-resident`/`--kv-grow`/k8v4、KV_PREFETCH（32K prefill -5.3%）。
- 预期收益：4-8 GB 卡上 64K+ 上下文可用（KV 驻 RAM，VRAM 只留热窗）。
- 潜在风险：很高——Metal 无 CUDA VMM 等价物，需 MTLHeap/驻留集管理新路径；GCN 无统一内存优势时 PCIe 等价链路（Thunderbolt/AGP 不存在，dGPU 走 PCIe）带宽是瓶颈。
- 修改范围：`patches/llama/metal/` 新补丁（独立大特性）。
- 验证：长上下文 tg/pp + 显存/RAM 水位 + 输出一致性（与全驻留对照）。

**P2-3 消息边界/近尾 checkpoint**
- 参考：Strata MESSAGE_BOUNDARY_CACHE（首次编辑 -33.1%，复用前缀 22,016→32,831 token）、PROMPT_CACHE_TAIL。
- 预期收益：编辑历史/分支对话（本项目 fork/branch 功能）重读量大幅下降——agent 式工作负载直接受益。
- 潜在风险：中——改变 checkpoint 粒度可能影响浮点归约顺序（Strata 明言"chunk 几何可能改变浮点结果"，需文本一致校验）；快照成本。
- 修改范围：`patches/llama/server/` 新补丁（基于 0038/0073 槽位 checkpoint 系列）。
- 验证：编辑型负载 TTFT 对照 + 贪心文本一致校验。

**P2-4 确定性开关**
- 参考：Strata `--deterministic`（~3% 解码代价，logits 逐位一致）；llama.cpp `--seed`；vLLM batch-invariant kernel（#75082）。
- 预期收益：基准/回归可复现（P0-1 补丁验证、基准对照都依赖它）；用户可复现自己的回答。
- 潜在风险：低——组合现有开关（固定 seed、关自适应项）即可起步。
- 修改范围：`ServerSettings` 组合开关 + 文档；后续引擎补丁消除残留时序项。
- 验证：同 prompt 双跑逐 token 一致 + logits dump 对照（借鉴 STRATA_LOGITS_DUMP 手法）。

### P3（持续，工程成熟度）

**P3-1 测量先行的补丁声明协议**
- 参考：Strata BENCHMARK_PROTOCOL/COMMUNITY_BENCHMARKS（同日对照、写明未测项）、DETAILS「历史数据明确标注」。
- 收益/风险/范围/验证：把"每个补丁性能声明带硬件+版本+运行次数"写入 CONTRIBUTING 与 CHANGELOG 习惯；零代码风险；文档+评审流程。

**P3-2 能力矩阵生成**
- 参考：Strata `tools/capability_table.py` + `docs/data/capabilities.json`（Packaged/Supported/Measured 三列，未测标 untested，禁止手改）。
- 收益：ToshLLM 的"硬件×模型×功能"支持表现从数据生成（GPU 族 wave64/wave32、显存档、模型家族），消除文档漂移；范围：新增 `scripts/capability_table.py` + `docs/data/`；验证：脚本自检+生成物 diff 审查。

**P3-3 引擎改动的奇偶校验测试**
- 参考：Strata `batch_test.py`（每槽解码=单跑逐 token）、`expdec_bench` 逐位校验、DETERMINISTIC logits dump。
- 收益：投机/批处理/内存补丁的"输出不变"证明成为合并前提；范围：测试 harness（脚本+固定 prompt 集）；验证：harness 自身跑通新旧构建对照。

**P3-4 CI 强化：区域标签 + 全门禁**
- 参考：Strata CI 强制 PR 标题 `[Engine]/[GUI]/…` 前缀；`tools/check` 全门禁（含三后端构建）。
- 收益：补丁类 PR 与 app 类 PR 分流审查；范围：`.github/workflows`；风险：macOS runner 成本；验证：PR 试跑。

---

## 7. 明确不适用 / 不建议

| 项 | 原因 |
|---|---|
| 移植 Strata 引擎本体 | 独立代码库+不同硬件谱系；ToshLLM 的 GCN wave64 Metal 补丁是独有资产，Strata Metal 仅 Apple Silicon |
| NVIDIA 专属特性（Green Contexts、EC connector、FP8 MLA） | 硬件不匹配 |
| 用 app 层调度器替代引擎槽位（休眠脚手架路线） | 已被证明是反模式：app 层看不到 token 级状态，Strata/vLLM/SGLang 的调度全在引擎内 |
| Strata 模型包（Compact/Balanced/Ultra）分发模式 | ToshLLM 多源 GGUF 下载+量化推荐已覆盖需求 |
| 立即对标 vLLM/SGLang 的 PD 分离、约束解码 | 数据中心特性，与单机会话场景无关 |

---

## 8. 本周期已落实

1. **`scripts/check-all.sh`**（P0-2）：六门禁单命令，`--list`/`--only` 支持，passed/failed/skipped 分报；本机全量运行通过（build、731 测试、metal 8/8、翻译、lint 0 违规、whitespace）。
2. **本报告**入库 `docs/`，与既有 `optimization-roadmap.md` 系列并列。
3. **P1-1 ngram 暴露**（`4b255a0`）：`--spec-type ngram-simple` 按模型 opt-in，投机链末位（DFlash > MTP > ngram），与 MTP 双向互斥，设置页独立行，8 个测试。
4. **P0-1 引擎重建**（`568b280`）：0054 补丁按新固定点上下文重建；dry-run 91/91、完整构建 407s、`test-engine.sh` 全过；本机引擎现为 309dc3403（Qwen 4 生效）。注意：#32358 晚于该固定点，未包含在内。
5. **P0-3 脚手架删除**（`0588766`）：8 个零调用模块 + 对应测试，-3,057 行（用户决策：全部删除）。
6. **P1-2 应用层槽位建议**（`39b225c`）：请求限制行在单槽时显示 Strata 式建议（驱逐后果 + 按模型头部计算的 KV 成本 + 一键两槽），`SlotAdvice` 纯逻辑 + 5 测试。引擎层槽位路由补丁未做（见上：#32358 需先抬固定点）。
7. **新引擎完整验证**（12-18）：`test-backend-ops` 全量 15532/15542 通过。失败分两类：
   - `TIMESTEP_EMBEDDING` ×4：EngineCheck `knownFailingOps` 已记录的已知上游失败（图像侧，早于 AMD 工作），符合预期。
   - `MUL_MAT_ID` ×6：**已修复**（12-19，`0126` 补丁）。根因是 toshgemm 补丁把上游的两遍 map0 换回单遍版：`sel +=` 把同一专家在一列内多个槽位的编号**求和**成一个损坏的条目，且每专家 `ne21` 的条目区间在重复 ID 下会溢出；修复分两层——map0 恢复上游两遍设计（计数 → 前缀和 → 填充，每个出现各占一条目，tpe 改存每专家 (base, count) 对，条目池改为 `ne20*ne21 + ne02`，比原 `ne02*ne21` 更小），消费端（`kernel_mul_mm_id` 与 wave64 版）加 chunk 循环按 `gridDim.x*NR1` 步长覆盖超出按 token 数定尺网格的条目——正常图（top-k 互异）循环恰好一次，热路径零开销。验证：MUL_MAT_ID 1286/1286、92 补丁全新 worktree dry-run、脚本端到端重建（357s）复现同一棵树、`test-engine.sh` 全过。

## 9. 建议的下一步顺序（12-18 更新）

已完成：① P0-3 用户决策全部删除（`0588766`）；② P0-1 引擎重建（`568b280`，91/91 补丁通过验证、构建与引擎测试全绿；0071 本地旧版保留，是否改用官方 `reference/pending` 新版待决策）；③ P1-1 ngram 暴露（`4b255a0`）；④ P1-2 应用层槽位建议（`39b225c`）。

剩余：

1. ~~**MUL_MAT_ID 重复 ID 边界失败的处置决策**~~：**已修复**（见第 8 节第 7 条，`0126` 补丁）。EngineCheck 不再报 `MUL_MAT_ID` 失败。已知遗留：`mul_mm_tensor.metal`（tensor-op 设备的 tile-descriptor 消费端）与 toshgemm 的 map0 格式不一致属既有状态（目标硬件 Intel Mac + AMD 无 tensor-op，路径休眠），未在本次修复范围内处理。
2. **引擎固定点抬升评估**：分支 HEAD（752103e9）含 #32358 跨槽前缀共享、#34350 service mode、#34318 --moe-cache-fit 等。抬升需对 92 个补丁重新验证（官方补丁按 309dc3403 重整，更新的固定点冲突面未知），并按测量协议做同日基准对照。
3. **ngram 与双槽的实机测量**：本机无模型。在有模型的机器上按第 6 节 P1-1/P1-2 的验证方式跑对照：代码编辑型 prompt 的 tg（ngram 开/关）、"长聊天+compaction+续轮"的首 token（单槽/双槽），记录硬件与版本。
4. **引擎层槽位路由补丁**（槽 0 保留活跃会话、短旁路请求进 LRU 槽、BYIELD 式抢占）：待固定点抬升后评估 #32358 是否已覆盖需求。
5. P2 项（自适应专家层、KV 流式化、消息边界 checkpoint、确定性开关）按第 6 节推进。
