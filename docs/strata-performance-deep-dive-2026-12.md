# Strata 高性能机制深挖与 ToshLLM 优化机会（2026-12-19）

> 承接 `upstream-analysis-strata-2026-12.md`（架构/调度/工程实践），本篇聚焦**性能机制**：
> Strata 的每个提速手段、其实测数字、ToshLLM 的对应现状、可移植性与优先级。
>
> 依据材料：Strata `docs/DETAILS.md`（213KB，0.2.34/引擎 0.1.84）、27 篇专题文档
>（BATCHING/KVA/EXPERTDEC/PREFILL_HEAD_ALIAS/BATCHED_DMA/AMD_HIP_PERFORMANCE/OLDER_GPUS 等）、
> 本项目 92 个引擎补丁与 `llama-tosh-dmoe.cpp`（2123 行）源码盘点。
> 论文 PDF 无法提取文本（8 页，疑为图像版），未纳入。

---

## 1. 前提：两个不可比的事实

1. **硬件利基不同**：Strata 的 Metal 后端只支持 Apple Silicon，AMD 走 HIP（Linux/Windows RDNA）；
   ToshLLM 的 Intel Mac + GCN（gfx803/gfx900 wave64）利基 Strata 完全未覆盖。
   因此所有"差距"都是**机制可移植性**问题，不是"Strata 在我们的硬件上更快"。
2. **架构基础不同**：Strata 是自建 C++ 引擎（原生 pack、GDN/QSA 混合架构、PLE n-gram 表）；
   ToshLLM 是补丁化 llama.cpp + 标准 GGUF。内核级技巧（EXPDEC、MMVQ、int8 融合 prompt）
   绑定其代码库，只能借思想、不能搬代码。

---

## 2. ToshLLM 已经对齐甚至更强的部分（诚实盘点）

对照 Strata 文档逐项核实过本项目源码/补丁，以下机制**已存在**，不应重复建设：

| Strata 机制 | 实测收益（Strata） | ToshLLM 对应 |
|---|---|---|
| 自适应专家层（热度学习 + 换入换出） | 核心卖点 | `llama-tosh-dmoe.cpp`：LFU + 惰性逐图衰减（decay 0.98）+ margin 晋升 + prefill 路由加权（tok_decay）+ wide/vram_promote 模式 |
| FETCH margin 晋升（路由差值门槛） | +5~10% decode | DMoE `margin`/`promo_stop`/`prefill_promote` 同族机制 |
| EXCHANGE_ROTATE（所有权移交免拷贝） | 同 token、省 ~1.4GiB 锁页内存 | `TOSH_DMOE_HOST_EXCHANGE` |
| 提示路径借用缓存槽（lend） | 8GB 卡 chunk 增大 | `LEND`/`LEND_RESERVE`/`LEND_TAIL`/`PREFILL_ARENA` |
| Batched DMA（成组上传） | 实验性，未证明提速 | **0019 已实现且更完整**：backend `read_batch_begin/end` 把小同步读并成一个设备往返 |
| 下一层专家磁盘预读 | — | 0033（disk lookahead）、0019（预取） |
| **路由器前探预取（L3_PF 同族）** | decode +5.8~6.0%（RTX 3090 + DDR4，慢池配置） | **0033 已实现**：`read_ahead()` 用当前层输入近似下一层输入、提前跑下一层 router 预测其 miss 专家并预读（"the next layer's input differs from this one's by this layer's update alone, so its router applied here picks most of the experts it will ask for"）——与 Strata L3_PF 同一思想同一近似 |
| 共享专家与 host 专家重叠 | — | 0063（35B shared expert ∥ host experts） |
| KV 量化家族（int8/q4/k8v4） | k8v4 -23% KV | turbo KV（0013/0083 wave64 协作版）、prism-ternary（0014）、量化 KV 类型已暴露 |
| MTP 投机 + prompt lookup | MTP 2.4-3.2 token/pass；lookup 代码编辑 +6-11% | MTP（0028/0040，含按架构调宽）、DFlash、**ngram-simple 已暴露（4b255a0）** |
| 会话缓存/检查点（槽位保留） | 首 token 2.2-2.4s→0.17-0.22s | `--slot-save-path`、`--cache-reuse 256`、0038/0039/0073 槽位前缀补丁、双槽建议（39b225c） |
| decode 内核家族（MMVQ/EXPDEC/多列） | 逐位精确提速 | wave64 matvec（0004/0005）、toshgemm（0006/0007）、q2_k matvec（0036）、低比特 decode（0053）、短行满车道（0065）、mxfp4 值表（0079）、router 归一化+共享门融合（0058） |
| 按模型实测校准 | — | `prefetchCliffByModel`（扫描实测预取崩溃点并门控）、`measuredProfile`、TOSH_AUTO 运行时文件（引擎写实际计划、应用读回） |
| 确定性模式 | ~3% 代价换可复现 | 未做（llama.cpp `--seed` 可组合起步，见前报告 P2-4） |

**结论**：机制清单上 ToshLLM 的 DMoE 与 Strata 自适应层是同代产物，部分（读批处理、槽位借用、
路由器前探）更完整或已对齐。真正的差距集中在下面各项——多数不是"缺机制"，而是"缺闭环"或"缺数据"。

---

## 3. 关键差距与优化项（按 收益×可行性 排序）

### G1 运行时闭环校准（最大差距，对慢 CPU 池机器收益最大）——**阶段一已交付；阶段二补丁 0128 已交付，A/B 待显存恢复**

- **Strata 做法**（DETAILS「Speed settings」，全部默认开）：
  - `pcie-frac` 自动精化：起始为探测值，**头几个 decode 窗**用 CPU 池每 miss 专家实测时间精化为
    `L/(L+kR)`（R=池速率，k 从 30GB/s 的 1.85 线性降到 12GB/s 的 0.8），限 [0.10,0.95]、至多改 3 次。
    实测：单卡 4 worker **56→79 tok/s**、2 worker **31→63 tok/s**；2×12GB 层分割 decode **+12%**。
  - `PREFILL_CPU_SHARE_AUTO`：CPU 分担上限按探测的链路速度定（T*=3.4×F，F=缺失专家流式时间）；
    14.1GB/s 下 4K prompt **4273→2077ms**（×0.49）。
  - 验证窗大小跟随实测轮次时间（`STRATA_SPEC_FIXED` 才固定）。
- **ToshLLM 现状**：TOSH_AUTO 计划**启动前**静态选定（VRAM/RAM 估算 + 按模型实测 cliff 门控）；
  DMoE 的 decay/margin 是固定默认；`TOSH_DMOE_STATS` 与 `dmoe_report_at_exit()` 已收集
  驻留率/上传量/稀有度分布——**数据在，反馈环不在**。
- **建议**：分两阶段。阶段一（应用层，低风险）：把 DMoE 统计接入现有遥测（ServerTelemetryView），
  让用户/我们看见命中率与 host 上传量。阶段二（引擎补丁）：有界自动精化——用窗口命中率与
  CPU/GPU 分段时间在运行中微调 margin/host 份额（仿 Strata 规则：改动次数封顶、范围夹紧、
  日志一行说明状态）。
- **预期收益**：Strata 同族规则在配置不足的机器上 decode +10~42%；基线机（i5-10500 + RX 570，
  DDR4 ~30GB/s）恰是 Strata 规则针对的"慢池"区间。
- **风险**：中（引擎热路径）；输出可能受舍入影响（Strata 注明"last bits"级差异）。
- **修改范围**：`llama-tosh-dmoe.cpp` + Server.swift 遥测；不动内核。
- **验证**：同日 tg/pp A/B（开/关精化）+ STATS 命中率 + needle/质量门槛 + 长会话稳定性。
- **阶段一（已交付，eab9628）**：Server.swift 注入 `TOSH_DMOE_STATS=1` +
  `TOSH_DMOE_STATS_EVERY=1024`（用户已设则不覆盖）+ 测试。数据已进遥测。
- **阶段二补丁 0128（已交付 2026-12-21，`TOSH_DMOE_CALIB` opt-in，默认关 = 零行为变化）**：
  有界闭环——每 `TOSH_DMOE_CALIB_WINDOW` 图（默认 256）比较该窗"每次命中的上传成本"
  （`t_up × promos/hits`）与"每次命中省下的 host 计算"（`t_cpu - 7us`）：划算则 admit
  ×0.85（更激进），churn 则 ×1.15（更保守）；夹紧在 [`TOSH_DMOE_CALIB_LO`=1.0,
  `TOSH_DMOE_CALIB_HI`=3×起点]，至多 `TOSH_DMOE_CALIB_MAX`=8 次改动后冻结；
  每次改动一行 stderr 说明，退出报告带汇总。仿 Strata 规则：改动封顶、范围夹紧、一行日志。
  信号全部来自既有测量（n_routed/n_miss/us_job/us_upload_*），无新热路径计数。
- **阶段二验证状态**：编译干净；94/94 补丁序列 dry-run 干净且逐字节复现 vendor 树；
  休眠冒烟绿（dense CPU-only、env 齐备：无 `tosh_dmoe`/calib 行、正常应答、干净退出）。
  **运行时 A/B 已完成（2026-12-21 重启后，3 对交错轮，详见协议文档历史节）——
  速度负结果**：两个干净对上 on 与 off 差 ±0.3% 内（中位 15.61 vs 15.59 t/s）；
  正确性在固有噪声带内（3 条 prompt 六轮逐字节一致，第 4 条的分叉早于校准之前即存在）；
  校准闭环行为合理（首窗 churn 检测上调、缓存变暖后回落，止于 ~1.5 ≈ 静态默认）——
  **它确认静态默认已接近平衡点，而非改进它**。维持默认关。第三对因计划器漂变
  （on 臂被降到 4 槽/层 vs off 臂 8 槽）作废并已入档；计划器漂变本身作为 DMoE 测量
  的可复现性威胁记录在案。Strata 的 +10~42% 未复现（机制不同：pcie-frac 是工作分担，
  本补丁是缓存准入阈值）。

### G2 ngram/lookup 参数的实测调优——**已完成（2026-12-19），推荐值已落入应用**

- **测量**（`docs/benchmark-protocol.md` 历史节，两轮矩阵 + 冒烟，输出一致性全过）：
  - 机制验证：ngram-simple 在 Metal/wave64 路径正常，逐字复述负载 +18~21%，无命中负载零开销。
  - **Strata 式短草稿（size-m 8）在本模型无收益**（+0.4%）——与其硬件结论相反。
  - **引擎默认（12/48）在"重复但发散"文本上 -6%**：命中但草稿被拒、验证白算。
  - **推荐：size-n 16 + size-m 16**——rewrite_a +21.5%、rewrite_b -0.3%、prose -0.1%；
    size-n 24 过度特异（收益归零），存在 sweet spot。
- **落地**：`ServerSettings.ngramSpecArgs` 从裸 `--spec-type ngram-simple` 改为带实测尺寸
  （16/16）；router INI 无法携带（引擎未映射 env），router 模式仍用引擎默认——已注释说明。
- **遗留**：35B MoE + DMoE 配置的验证（ngram 与 MTP 互斥，仅对无 MTP 头模型有直接意义）；
  接受率自适应门控（Strata 有、llama.cpp ngram 没有）是引擎级后续项，16/16 已把其主要危害
  （发散负载 -6%）压到 -0.3%。
- **30B 级验证（2026-12-20，Qwen3-30B-A3B classic ncmoe，详见协议文档历史节）**：
  DMoE 在该机器×模型组合下不可行（专家 arena < 1046 MiB 有效下限，计划器回退 CLASSIC_NCMOE，
  与应用现有 legacy 选择一致）。结果**反转了收益**：16/16 在复述负载 -0.4%/-3.6%、prose 持平；
  默认 12/48 在发散负载 **-24.5%**。机制解释：CPU 专家形态下验证窗代价随行数线性增长，
  摊销不回来；GPU 驻留形态下验证并行、权重读一次才成立。
  **结论修正**：ngram 的适用域 = GPU 驻留模型；CPU 专家形态应关闭。16/16 因跨形态稳健
  （灾难从 -24.5% 收敛到 -3.6%）维持为推荐值；应用帮助文本已如实标注形态依赖。
  DMoE 栈、MTP 相对值、磁盘专家/read_ahead 实测顺延（配置不可行或无草稿头，已入档）。

### G3 路由器前探预取——机制已存在且门控明确，缺的是"开启它的模式"（源码核实）

- **机制**：`llama-tosh-dmoe.cpp` 的 `read_ahead(nl)`——用当前层激活近似下一层输入、
  提前跑下一层 router（float 权重）、取前 `n_used + n_used/2` 名，对不在 VRAM 的
  （`vram[...] < 0`）调 `tosh_hostcache_prefetch` 预读；host executor 的 leader 循环在
  有 miss 与无 miss 两条分支都会前探。引擎日志已报告 `read ahead N` 计数与命中率。
- **精确门控**（源码核实）：router 权重仅在
  `TOSH_AUTO_DISK_EXPERTS=1`（磁盘驻留专家模式）**且** host cache 开启时保留
  （`TOSH_HC_DECODE_AHEAD=0` 可关）。**应用从不设置 `TOSH_AUTO_DISK_EXPERTS`**；
  tosh-plan 中该开关默认关（未设 env 即 false），计划里磁盘模式显示为 DISK/REJECT 分叉。
- **与 Strata L3_PF 的真实差异**：Strata 的 L3_PF 给 **RAM 驻留**专家做前探预读
  （+5.8~6.0%，RTX 3090 + DDR4 慢池配置）；ToshLLM 的 host bank 本身就是 RAM 驻留
  （专家已在内存，host 直接就地计算，**无读可预取**），前探预读只对"磁盘/有界缓存
  溢出"模式有意义——而该模式默认关闭。
- **行动项**（按优先级）：
  (a) 产品决策：是否在应用侧暴露/自动启用磁盘专家模式（`TOSH_AUTO_DISK_EXPERTS`）——
      它同时打开前探预取，并让"专家装不进 RAM"的模型可跑；需按 G7 协议实测收益与
      磁盘延迟代价后再定默认值。
  (b) 若启用磁盘模式：按协议测 `read ahead` 计数与 tg A/B（开/关 `TOSH_HC_DECODE_AHEAD`）。
  (c) RAM 全驻留配置下无前探是**合理的**（无读可预取），不是缺口；Strata 数字不可直接搬。
- **硬件前提（2026-12-21 dry-run 裁定，证据见协议文档历史节）**：磁盘专家模式以 DMoE 可行
  为前提，而 DMoE 需要"注意力/稠密 + KV + 计算 + arena 下限（788-1046 MiB）"装进显存——
  48GB Qwen4-35B Q6_K_XL 需 4.98-5.26GiB 私有显存 > RX 570 整卡 3.82GiB，**4GB 卡上任何
  ToshLLM 模式都跑不了该模型**。G3 实测与 DMoE 有界缓存验证需要 ≥8GB 显存的卡；
  在 4GB 卡上本项目的现实形态就是 classic ncmoe（应用对 30B 的现有选择）。

### G4 驻留偏置路由（ROUTE_PRIOR 家族——高收益高风险，最后做）——**补丁 0129 + 质量 harness 已交付；运行时门槛待稳定显存**

- **Strata 做法与教训**（完整弧线，值得全文照抄其诚实）：`ROUTE_PRIOR=1.5` 让 router 偏向已在
  卡上的专家：RTX 3060 12GB IQ3_XXS 故事 **+15%**、代码 **+37%** decode；**但**长 agent 会话
  质量下降（10 任务通过 4.5 vs 关闭时 5.6；2.0 档出现复制/代码缺陷）→ 曾默认开、**10-29 被
  owner 决策收回为 opt-in**，UI 只在 ≤13GB 独显卡显示，附任务级质检说明。
- **ToshLLM 现状**：无路由影响（`TOSH_DMOE_MASK` 是正确性矩阵测试开关，非性能偏置）。
- **建议**：仅当 G1-G3 落地且**质量 harness 就绪**（Strata 式：任务通过率 + 强制 token KL 对照，
  参照其 DECISION-TAIL-SKIP 文档格式）后，做 ≤8GB 卡的 opt-in 档；文档原样继承其质量警告。
- **预期收益**：小显存卡 decode +15~37%（Strata 数字，幅度依缓存命中率）。
- **风险**：高（质量回归是实测过的）；必须 opt-in + 质检门。
- **修改范围**：router 补丁 + 设置行 + 质检脚本。
- **验证**：Strata 式任务套件 + KL 对照 + tg A/B。
- **交付状态（2026-12-21）**：
  - **质量 harness**（`scripts/quality-gate.py`，Strata bench-results 格式）：HumanEval
    （沙箱 `python3 -I` + 10s 超时跑题目测试）+ GSM8K（`random.Random(0)` 采样，末行
    `ANSWER:` 数值相等）+ TruthfulQA-MC（1 正确 + 3 错误选项、seed 42 洗牌、字母相等）——
    MMLU-Pro 在本网络不可得（HF 被墙、其 GitHub repo 404），以 TruthfulQA-MC 顶替并入档。
    prep/run/score 三段：tasks.jsonl（带 SHA-256）、每配置全新服务器、per-question
    JSONL + CSV、discordant 题上的精确 McNemar、top-1 一致率。2B 冒烟全绿（三个评分器、
    McNemar、一致率路径全过；同配置两轮 6/6 逐字节一致）。KL 对照需引擎侧 logits dump，
    列为后续项——v1 门槛 = 任务通过率 + top-1 一致率（决策相关的两个信号）。
  - **引擎补丁 0129**（`TOSH_DMOE_ROUTE_PRIOR`，opt-in，默认 0 = 关）：top-k 前给常驻
    专家的 gate 概率加 prior 质量（新 op `GGML_OP_TOSH_DMOE_ROUTE_BIAS`，Metal kernel 读
    该图提交时钉住的版本表——与其余 DMoE 读同一 pre-pass 钉版），权重仍取自无偏置的
    probs，MTP/dflash 预选路径不受影响（那里没有选择步骤）。
    验证：编译干净；95/95 序列 dry-run + 13 个触及文件逐字节复现；kernel 过 `metal -O3`，
    预编译 fingerprint 已刷新（快速启动恢复）。
  - **机制证明 + 速度 A/B（2026-12-21 重启后，完成）**：ref vs `TOSH_DMOE_ROUTE_PRIOR=0.05`，
     同配置，30B DMoE ctx 2048。**命中率 30.95% → 82.41%**（host 作业 34727 → 8849，÷4；
     驻留槽 348/384 → 384/384 满；uses/promotion 5.4 → 90.9）。**交错 tg A/B（3 对，引擎日志）：
     ref 中位 16.09 t/s，bias 中位 24.08 t/s，+49.7%，bias 三轮全胜无重叠**；pp（n=1 冒烟）
     87.87 → 138.38 t/s。host 专家计算正是瓶颈，命中大涨直接兑换成 decode 大涨。
     计划用 reserve 128 作稳定余量；默认 reserve 512 经探测亦 VALID（正确 env 下）。
     **更正**：午后那次"环境退化/计划被拒"实为冒烟脚本的 zsh 词分裂 bug（`env $BASE` 未分裂
     → `TOSH_AUTO_MIN_ARENA_MIB=300` 未达服务器 → arena 下限回到 1046 → required 虚高被拒），
     并非环境；正确 env 下计划稳定 VALID。
  - **质量门槛顺延（非跳过）**：环境已稳定（重启后），但测试模型是 Qwen3-30B-A3B-
    **Thinking**-2507——强制思考，`enable_thinking=false`（template kwarg）、`--reasoning off`、
    `--reasoning-budget 0` 三种关闭方式全部无效（推理涌进内容、答案截断）。DMoE 速度
    （~14 t/s）× 思考（每题 token ×5-10）→ 有意义样本（每套件 ≥50 题）需 **>4 小时/臂**，
    超出干净窗口；本地无非思考 30B 变体。**补丁保持 opt-in 默认关**（安全），门槛待
    非思考变体（Instruct-2507）或更快机器时补跑——harness 与补丁已就绪，五要素见协议文档。

### G5 专家热度画像 + 用户轨迹重排——**阶段一已交付并完成运行时验证（2026-12-21，补丁 0127）**

- **Strata 做法**：随发布携带按模型排序的专家画像（`make_profile.py` 从 `--dump-routing trace.bin`
  生成；`--expert-profile fixed ranked`；用户轨迹 `--reorder` 优先）。其 AMD 实测配置干脆
  **关自适应层**（`--adapt-every 0 --pcie-frac 0`）用固定排序画像 + resident CPU experts——
  说明某些配置下静态画像不输自适应层。
- **阶段一落地**（全部 env 门控，默认关 = 零行为变化）：
  - **引擎**（补丁 0127，`llama-tosh-dmoe.cpp`）：`TOSH_DMOE_TRACE_OUT=<path>` 在驻留策略
    关闭时把路由轨迹落盘（decode 环 + prefill 记录环两路计数，含 dropped 诚实计数）；
    `TOSH_DMOE_PROFILE=<path>` 启动时用既有轨迹播种 LFU 分数（与在线分数同单位 +1/路由，
    同 0.98/图衰减——暖 opening window 后让位给实测；形状不符的画像拒绝并告警，绝不静默错配）。
    格式：头行 `tosh-dmoe-trace 1 <layers> <experts> <total>` + 每层一行计数（纯文本，免 JSON 依赖）。
  - **工具**（`scripts/expert-profile.py`）：`merge`（多轨迹合并成画像，形状校验）+ `rank`
    （每层热度排行）。合成数据 roundtrip 校验过合并总数精确（抓出过别名的双重计数 bug）。
  - **验证状态**：编译干净、93/93 补丁序列 dry-run 逐字节一致、env 齐备的 CPU-only 启动/关闭
    冒烟全绿（DMoE 关时无 trace 文件 = 正确休眠）。**运行时验证已完成（2026-12-21，
    30B DMoE，cold/seeded/cold2 三轮）**：cold 轮落盘 367960 条路由（dropped 0）；seeded 轮
    日志确认播种（5731/6144 专家有热度），graph-64 resident 88 vs cold 方差带 73~75、
    promotions/evictions 同步骤降——暖 opening window 真实；全程命中率持平（种子如设计
    让位给实测）。工具 `scripts/dmoe-trace-check.py`，五要素与细节见 12-21 协议文档。
- **阶段二待办**：应用接线（画像文件约定 + env 传递 + 设置项）；用本项目基准 prompt 集为
  热门 MoE 生成出厂画像；收益实测（首 turn 命中率/TTFT A/B）。
- ** arena 下限修正（2026-12-21）**：计划器的"有效下限"输入是 **`TOSH_AUTO_MIN_ARENA_MIB`**
  （`max(256, env, 模型推导默认)`），不是 `TOSH_DMOE_MIN_ARENA_MIB`（那是计划的输出）。
  此前"手动下限压不动"的探测用错了变量。30B 的推导下限 1046 MiB 可由该输入压低——
  **关 Parallels 后 30B ctx-2048 + 低下限的 DMoE 可行性需重测**，那将是 G5 运行时验证的载体。
  已重测（重启后）：ctx 2048 + `TOSH_AUTO_MIN_ARENA_MIB=300` 给出 VALID 候选
  （arena 324 MiB / private 1968 MiB），G5 运行时验证已在该载体上完成（见上）。

### G6 输出头/提示缓冲 VRAM 轮用（4GB 卡的 prefill 天花板）——**spike 完成：机制可用但属深水手术，暂缓待 G4 数据**

- **Strata 做法**（`--prefill-head-alias`，opt-in，8GB 卡）：输出头（417MiB）只在生成时需要、
  提示缓冲只在读 prompt 时需要 → 启动时卸头（MTP 草稿行先拷出），头的 VRAM 计入空闲
  （缓存槽 508→749），prompt 路径借槽；首个生成 token 前读回（中位 20ms）。
  **chunk 阶梯实测**：256→2048 token 对应 prefill 185.5→667.1 tok/s——小显存卡上
  **prefill 速度几乎只由 chunk 大小决定**。
- **ToshLLM 现状**：4GB 卡同样受 chunk 天花板约束；现有对策是压力下降 MTP 头（0064）+
  turbo KV + auto plan，没有"头/提示缓冲轮用"。
- **建议**：先做**可行性 spike**（llama.cpp 图对头张量的常驻假设、Metal 缓冲生命周期、
  与 DMoE arena 的相互作用），评估后再决定是否立项。预期是深水区引擎手术。
- **预期收益**：若落地，4GB 卡 prefill 大幅提升（Strata 阶梯 ×chunk 扩大）。
- **风险**：高（复杂度/正确性）；spike 先行避免沉没成本。
- **验证**：spike 报告（可行性、内存账、回退路径）→ 若立项：chunk 大小 + prefill tg 对照。
- **Spike 结果（2026-12-21，源码 + 实际加载日志核实，未跑模型）**：
  - **头的放置（关键事实）**：Qwen3-30B-A3B 为 tied embedding——`qwen3moe.cpp` 的 `output`
    在 GGUF 无 output.weight 时回退为 token_embd 的 `TENSOR_DUPLICATED` 副本；而 DMoE 实际
    加载日志（30B ctx 2048）显示 `offloading output layer to GPU`，**CPU 缓冲 16906.92 MiB
    （专家库 + 输入嵌入）/ MTL0_Private 缓冲 784.42 MiB（注意力 + 稠密 + 输出头）**——
    头是 GPU 上可分离的一份副本（Q4_K 151936×2048 ≈ 176 MiB），输入嵌入在 host。
    **结论：Strata 的卸头机制在本模型上机械可行**（头独立可卸；PCIe 3.0 读回 ≈ 13~20 ms，
    与 Strata 中位 20 ms 同量级；输入嵌入在 host 不受影响）。
  - **chunk 阶梯已存在**：`tosh-plan.cpp` 的 `pick_ub`（512→1024→2048）已按"prefill 收益
    vs arena 损失（至多 bank/arena 的一成）"权衡；本配置选 512（更大 chunk 超出 arena 预算）。
    `high` 门（n_used/n_expert > 1/16）使本模型（8/128 = 恰 1/16，非严格大于）永不选 2048。
    Strata 的"prefill ∝ chunk"洞见已在计划器内、且已按 arena 代价正确门控。
  - **手术代价（证实深水预判）**：头在模型缓冲（MTL0_Private）内—— freeing 需把头拆成
    专用缓冲（模型加载路径改动）；图在每次算 logits 时引用 model.output——需要头状态机
    （卸出 → 首批 logits 前读回）+ 条件建图；arena 在加载期定尺（"卡上剩余"）——头必须在
    定尺前缺席或先释放才能把收益让给 arena（计划器集成）；MTP 交互（0064 已压力降头，
    Strata 需"草稿行先拷出"）。生成起点 +15~20 ms 读回（128+ token 生成可忽略）。
  - **收益估算**：+176 MiB 给 arena（现 300~800 MiB → +22~58%；每槽专家 ≈ 2.7~5.3 MiB →
    +33~65 槽 ≈ Q=8 下 +0.7~1.4 槽/层，+9~17% 容量）→ 命中率小幅上升；或给 KV。中等偏小、
    真实，且本卡 arena 确是约束。
  - **裁定：暂缓立项**。机制可用（非死路），但深水手术 + 中等收益；**等 G4 门槛数据**——
    若路由偏置把命中率推高，arena 边际价值下降（每槽 miss 更少）；若偏置中性/负面，
    arena 扩大更有吸引力。G4 后复议，与 deep-dive"先评估后立项"一致。

### G7 基准协议硬化（零风险，其他一切的地基）

- **Strata 做法**（BENCHMARK_PROTOCOL/AMD_HIP_PERFORMANCE）：专用空闲服务器、**臂间重启引擎**、
  以引擎日志时序记录为数据源、合成 prompt 序列固定、"**绝不把被取消请求的时序行当吞吐证据**"、
  同日对照、社区报告须写明未测内容。
- **ToshLLM 现状**：Benchmarks 模块（llama-bench 解析、真实负载、中位数）已有，但缺
  "臂间重启/日志为准/排除取消请求/同日基线"这些协议规则。
- **建议**：把协议写进 CONTRIBUTING/基准模块注释与输出头；G1-G6 的任何 A/B 都按此执行。
- **风险**：无。

---

## 4. 评估过、判定不移植的机制

| 机制 | 不移植的原因 |
|---|---|
| KVA 近似 late-layer 读取（prompt +11~28%） | 绑定其原生混合架构的可别名状态（GDN 递归/QSA 页）；标准 transformer GGUF 无此状态。**借其做法**：任何近似优化必须带任务套件 + KL 质检、opt-in、文档写明质量代价（其 split-24 agent 0/10 的教训） |
| Route tail skip（×1.29 decode） | Strata 自己默认关（KL 0.0126、top-1 一致率 97.3%）；质量换速度的先例已按 G4 的教训处理 |
| Green Contexts / batched DMA / cudaMemcpyBatchAsync | NVIDIA 专属；batched DMA 在 Strata 自己都标注"未证明提速"，且 ToshLLM 0019 已有更完整的读批处理 |
| AVX-512 VNNI / hybrid 线程亲和 / hipBLASLt 校准表 | 基线机 Comet Lake 无 AVX-512；Intel Mac 无大小核；Metal 无 hipBLASLt |
| Strata 模型包格式（Q2_0/GSQ-RCO/SQ-64/NVFP4） | 其自有量化家族与分发模式；ToshLLM 走标准 GGUF + 量化推荐，已有 0036（q2_k matvec）等自家格式支持 |
| Strata 引擎内核本体（EXPDEC/MMVQ/int8 融合） | 代码库不同；ToshLLM 的 wave64/toshgemm 家族是同一思想在其硬件上的对应物（见第 2 节表） |

---

## 5. 建议实施顺序

```
G7 基准协议（立即，纸面规则）                        [已交付 eab9628]
 → G2 ngram 参数 A/B（立即，零引擎改动，产出推荐默认值）  [已交付，16/16 入应用]
 → G3 前探预取的覆盖确认与实测（零新改动，纯测量；收益理论上已在）
                                                      [静态分析已交付；实测待 ≥8GB 显存卡]
 → G1 阶段一 DMoE 统计进遥测（应用层，低风险）          [已交付 eab9628]
 → G5 热度画像 + 轨迹导出（数据 + 工具）                [已交付 0127 + 运行时验证通过]
 → G1 阶段二 运行时闭环精化（引擎，最大收益，需 G7 协议护航）
                                                      [补丁 0128 + A/B 已交付：负结果，维持默认关]
 → G4 驻留偏置路由（仅当质量 harness 就绪；opt-in + 质检门）
                                                      [补丁 0129 + harness 已交付；机制证明完成（命中 31%→82%）；质量门槛延后（Thinking-only 模型）]
 → G6 头/缓冲轮用 spike（4GB 卡 prefill，深水区，先评估后立项）
                                                      [spike 完成：机制可用但深水手术，暂缓待 G4 数据]
```

每项完成都按 Strata 文化记录：硬件、版本、运行次数、中位数/区间、未测内容——
这些数字是下一个决策的依据，不是装饰。
