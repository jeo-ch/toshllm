# ToshLLM 基准测量协议

> 依据 Strata 的 `BENCHMARK_PROTOCOL.md` / `COMMUNITY_BENCHMARKS.md` 与本项目测量实践整理
>（见 `strata-performance-deep-dive-2026-12.md` G7）。**任何性能声明——提交信息、文档、
> 优化决策——都必须按本协议产生，否则标注"未确认的静态分析"。**

## 规则

1. **数据源是引擎日志，不是客户端计时**。llama-server 每请求输出
   `prompt eval time` / `eval time`（tok/s）；以这些行为准，客户端墙钟只作旁证。
   被取消或失败的请求的时序行**绝不**计入吞吐证据（Strata 原文规则）。
2. **臂间重启引擎**。每个测试臂用全新的服务器进程（模型重新加载、图重新分配），
   避免上一个臂的缓存/内存状态渗进来。
3. **交错轮次**。多于一个臂时按 A,B,C 再 C,B,A 至少两轮交错执行，抵消热漂移与
   系统噪声；报告每臂的中位数与全部单次运行值。
4. **专用空闲机器**。测试期间不跑构建、不跑测试套件、不开重负载应用；
   记录当时机器上还有什么在跑。
5. **同日对照**。新旧构建/参数的对比在**同一天**跑（系统更新、天气导致的环境温度
   都会漂移）；跨日数字只作历史参考并明确标注日期与版本。
6. **记录五要素**：硬件（机型/GPU/内存/磁盘）、引擎版本（commit + 补丁序列状态）、
   完整参数（含环境变量）、运行次数、负载定义（prompt 集、温度、max_tokens）。
   缺任何一项的测量只能进"历史"节，不能支撑默认值决策。
7. **暖机与稳态**。每臂先发一个不计数的暖机请求；测量请求固定温度 0（或固定 seed）、
   固定 max_tokens、固定 prompt 集。
8. **正确性门槛先于速度**。投机解码/批处理/内核类改动先证明输出一致
   （贪心逐 token 相同，或按 Strata 的 KL/任务套件口径量化差异），再谈提速；
   "text equality, not a bit-exactness proof" 这类限定语要原样保留。
9. **负结果入档**。变慢的开关、失败的尝试写进文档（Strata 把 R9700 上 batch-mtp
   -21.9% 如实记录）；它们是下一个决策的依据。
10. **未测内容明示**。报告写明"没测什么"（卡型、上下文长度、负载类型），
    读者不该从沉默里推断覆盖。

## 本项目现有工具

| 工具 | 用途 |
|---|---|
| `Sources/Benchmarks/`（应用内） | llama-bench 解析、真实负载、中位数、带签名的分享工件 |
| `scripts/ngram-ab.py` | 投机解码参数的协议化 A/B（重启臂、交错轮次、日志计时、输出一致性门槛） |
| `Tests/PerformanceTests.swift` | 回归性能（解析/渲染等 CPU 侧） |
| 引擎 `TOSH_DMOE_STATS` / `TOSH_DMOE_STATS_EVERY` | DMoE 驻留/命中遥测（应用默认开启，见 Server.swift） |
| `scripts/dmoe-trace-check.py` | G5 机制验证：cold/seeded/方差对照三轮 DMoE（trace 落盘、播种确认、早期驻留统计；`-lv 4`、日志+stderr 双流采集） |

## 历史测量

（按日期追加：日期、五要素、结果、结论。Strata 的 `docs/bench-results/` 是格式参照。）

### 2026-12-19 ngram-simple 参数矩阵第一轮（Qwen3-VL-2B，机制验证）

- **五要素**：iMac20,1（i5-10500，64GB DDR4）+ AMD RX 570 4GB（gfx803，wave64），macOS 15.8.4 x86_64；
  引擎 = 固定点 309dc3403 + 92 补丁（含 0126，12-18 重建）；模型 = Qwen3-VL-2B-Instruct-Q8_0.gguf
  （1.83GB，`-ngl 99` 全驻留，ctx 8192，temperature 0，max_tokens 384）；负载 = 3 个固定 prompt
  （rewrite_a：JSON 逐字复述改键名；rewrite_b：Markdown 复述改版本号/勾选框；prose：开放式问答对照）；
  4 臂 × 2 轮交错（正/反序），臂间全新服务器进程 + 暖机丢弃；原始记录 `/tmp/ngram-ab-full.json`
  （脚本自动生成的当轮副本；`--out` 持久化）。
- **结果**（中位 tg t/s，两轮）：

| 臂 | rewrite_a | rewrite_b | prose |
|---|---|---|---|
| baseline | 40.85 | 43.16 | 45.05 |
| ngram-default（12/48/1） | **49.55（+21.3%）** | **40.52（-6.1%）** | 44.91（-0.3%） |
| ngram-m8（12/8/1） | 41.01（+0.4%） | 43.27（+0.3%） | 44.97（-0.2%） |
| ngram-m16（12/16/1） | 48.20（+18.0%） | 40.98（-5.1%） | 44.92（-0.3%） |

- **输出一致性门槛**：全部臂 × prompt 的贪心文本逐字符相同（`output_differences: none`）——
  投机未改变答案，速度数字可用。
- **结论**：
  1. ngram-simple 在"逐字复述型"负载上真实提速（+18~21%），无命中负载零开销（prose 平坦）——机制在本引擎/Metal/wave64 路径上工作正常。
  2. **Strata 式短草稿（m8）在本模型上无收益**——与 Strata 在其硬件/模型上的 +11~14% 相反；短窗的验证开销摊不薄。
  3. **重复但发散的文本是负资产**（rewrite_b -5~6%）：命中了 n-gram 但续写 diverge，草稿被拒、验证白算。这正是 Strata"按实测接受率门控"的实证理由——llama.cpp 的 ngram-simple 没有这种自适应门控。
  4. 待第二轮回答：更长的 lookup（size-n 16/24，更高精度命中）能否保住 rewrite_a 收益、收窄 rewrite_b 损失。
- **未测**：35B-A3B MoE + DMoE 配置（应用主战场；ngram 与 MTP 互斥，MTP 模型上 ngram 不可达——本矩阵只对无 MTP 头的模型有直接意义）；采样温度 >0；更长上下文。

### 2026-12-19 ngram 参数矩阵第二轮（精度假设，同日同机）

- **五要素**：同第一轮（同机、同模型、同负载、同引擎）；4 臂 × 2 轮交错；原始记录
  `/tmp/ngram-ab-round2.json`。新臂：`size-n 16 + size-m 16`、`size-n 24 + size-m 16`。
- **结果**（中位 tg t/s）：

| 臂 | rewrite_a | rewrite_b | prose |
|---|---|---|---|
| baseline | 41.09 | 43.04 | 45.02 |
| default（12/48/1） | 49.49（+20.4%） | 40.24（-6.5%） | 44.83（-0.4%） |
| **n16-m16（16/16/1）** | **49.91（+21.5%）** | **42.91（-0.3%）** | 44.98（-0.1%） |
| n24-m16（24/16/1） | 41.09（0.0%） | 43.12（+0.2%） | 45.16（+0.3%） |

- **输出一致性**：全部臂逐字符相同（`output_differences: none`）。跨轮复现：baseline
  rewrite_a 40.85（R1）vs 41.09（R2），default 49.55 vs 49.49——轮间漂移 <1%。
- **结论**：
  1. **精度假设成立**：更长的 lookup（16-gram）命中更精确——rewrite_a 收益全保（+21.5%），
     rewrite_b 的发散损失从 -6.5% 收窄到 -0.3%；更短的草稿上限（16）减少拒绝草稿的验证浪费。
  2. size-n 24 过度特异：短 prompt 里找不到 24-gram 命中，收益归零——lookup 长度存在 sweet spot。
  3. **推荐默认（本引擎/本硬件类、无 MTP 头模型）：`--spec-ngram-simple-size-n 16 --spec-ngram-simple-size-m 16`**，
     已落入 `ServerSettings.ngramSpecArgs`（4b255a0 的暴露通道）。引擎默认（12/48）不推荐：
     发散负载 -6%。
  4. router INI 预设无法携带这两个参数（引擎未给它们映射环境变量）——router 模式仍用引擎默认，
     已在代码注释与 deep-dive 文档中如实记录。
- **未测**：35B MoE + DMoE；温度 >0；>8K 上下文；MTP 模型（互斥不可达）。n24-m24+ 组合未扫。

### 2026-12-20 ngram 矩阵第三轮（Qwen3-30B-A3B Q4_K_M，classic ncmoe，30B 级验证）

- **五要素**：iMac20,1（i5-10500，64GB DDR4）+ AMD RX 570 4GB（gfx803，wave64），macOS 15.8.4 x86_64；
  引擎 = 309dc3403 + 92 补丁；模型 = qwen3:30b（Qwen3-30B-A3B Q4_K_M，17.7GB，Ollama blob 直读，
  NVMe）；ctx 4096，temperature 0，max_tokens 384，`-ngl auto`；
  环境 = `TOSH_AUTO=1` + `GGML_SCHED_PREFETCH_EXPERTS=1` + `GGML_CPU_NO_REPACK=1`；
  3 臂 × 2 轮交错，臂间全新进程 + 暖机；测量期间 Spotlight 索引在跑（load ~4，已计入噪声）；
  原始记录 `/tmp/ngram-30b-matrix.json`。
- **配置裁定（dry-run 取证，`TOSH_AUTO_DRY_RUN=exit`）**：DMoE 在该机器×模型组合下**不可行**——
  全部候选因专家 arena 低于 1046 MiB 有效下限被拒（699/953/893/773/403/0 MiB 各种切法），
  手动 `TOSH_DMOE_MIN_ARENA_MIB=600/400` 无法压低该下限；计划器回退 **CLASSIC_NCMOE**
  （46 专家层在 host）——与应用对该模型的现有选择（`executionMode=legacy`）一致。
  classic 基线 tg ≈ 10.4-10.8 t/s。
- **结果**（中位 tg t/s）：

| 臂 | rewrite_a | rewrite_b | prose |
|---|---|---|---|
| baseline | 10.47 | 10.50 | 10.72 |
| ngram 16/16 | 10.43（-0.4%） | 10.12（-3.6%） | 10.72（0%） |
| ngram default 12/48 | 9.83（-6.1%） | **7.92（-24.5%）** | 10.79（+0.7%） |

- **输出一致性**：全臂逐字符相同（`output_differences: none`）。
- **结论**：
  1. **ngram 的收益是部署形态相关的**：GPU 驻留模型（2B dense）验证窗并行、权重读取一次摊销
     → +21%；CPU 专家形态（classic ncmoe，46 层在 host）验证窗的 CPU 代价随行数线性增长，
     摊销不回来 → 收益消失、发散负载受损。
  2. **12/48 默认在 CPU 专家形态下是灾难**（rewrite_b -24.5%：48 token 草稿上限 = 最长 49 行
     验证窗）；16/16 把同一负载的损失压到 -3.6%——**跨形态稳健性也支持 16/16**。
  3. prose 对照全臂持平：无命中时零开销的结论跨模型/跨形态成立。
  4. **应用侧行动**：ngram 开关的帮助文本已如实标注形态依赖（小模型 GPU 驻留 +21%；
     CPU 专家形态中性或更慢）；16/16 维持为推荐值。
- **未测**：DMoE 栈（本机该组合不可行）；MTP（无兼容草稿头）；磁盘专家模式与 read_ahead
  （classic 模式无磁盘专家，G3 实测顺延——需要触发磁盘模式的配置，如 48GB Q6_K_XL 或更小
  host 预算）；温度 >0；MTP 模型上的 ngram/MTP 相对值。

### 2026-12-21 48GB Q6_K_XL 磁盘专家模式轮——可行性裁定（未执行，dry-run 证据）

- **五要素**：iMac20,1 + RX 570 4GB（gfx803 wave64），macOS 15.8.4；引擎 = 309dc3403 + 92 补丁；
  模型 = Qwen4-35B-A3B UD-Q6_K_XL（48.6GiB，2 分片，/Volumes/cs，146MB/s）；
  MTP 头 = mtp-Qwen4-35B-A3B-Q8_0（1.9GiB，存在但随模型不可行而搁置）；
  探测方式 = `TOSH_AUTO_DRY_RUN=exit`（只算计划、不加载模型）。
- **裁定证据**：
  - `TOSH_AUTO=dmoe` + `TOSH_AUTO_DISK_EXPERTS=1`（ctx 4096/2048）：**全部候选被拒**——
    dmoe 私有显存需求 4981 MiB（arena 0 < 有效下限 788）、full_gpu 28485 MiB、legacy "does not fit"；
    `required_vram 5.26 GiB vs 卡总容量 3.82 GiB`。
  - `TOSH_AUTO=1`（计划器自选）：PLAN_UNSUPPORTED / NO_SAFE_FALLBACK。
  - **结论：RX 570 4GB 无法以任何 ToshLLM 模式运行该模型**。DMoE 的私有显存需求
    （注意力/稠密权重 + KV + 计算缓冲 + arena 下限）超过整卡容量；磁盘专家模式以 DMoE
    为前提 → **G3 read_ahead 与 DMoE 有界缓存形态的实测需要 ≥8GB 显存的卡**
    （Strata 自己的支持底线也是 6GiB 起）。MTP 臂同理搁置（头与 35B 配对，30B 无兼容头）。
- **瞬态发现（影响一切复测）**：测量时 Parallels 虚拟机在跑（29.2GB RSS + GPU 占用），
  可用显存从 3.14GiB（12-19）跌至 0.77GiB（12-21），**连昨天可行的 30B classic 配置
  当时也被计划拒绝**。30B 级复测前需先关闭虚拟机。
- **未测**：48GB 全部项目；G3 read_ahead；MTP 相对值；DMoE 有界缓存形态。
  这些项的硬件前提已写入 deep-dive 文档（G3/G6 节）。
- **修正（2026-12-21 晚些时候）**：上条"手动 `TOSH_DMOE_MIN_ARENA_MIB=600/400` 无法压低该下限"
  用错了变量——`TOSH_DMOE_MIN_ARENA_MIB` 是计划的**输出**；真正的输入是
  **`TOSH_AUTO_MIN_ARENA_MIB`**（`tosh-plan.cpp`：`min_arena = max(256, env, 模型推导默认)`）。
  压低该输入后 30B 的 DMoE 可行性（ctx 2048 使 KV 减半、arena 需求下降）待干净显存下重测；
  48GB 模型的裁定不受影响（其 DMoE 私有需求 4.98GiB > 整卡 3.82GiB，与 arena 下限无关）。
  修正已验证：`TOSH_AUTO_MIN_ARENA_MIB=300` 的 dry-run 拒绝原因从"under 1046"变为"under 300"。
- **环境退化记录（2026-12-21 深夜，Parallels 关闭后）**：GPU 工作集进入退化态——
  总工作集 3.82GiB（12-19/20）→ 1.96 → 2.92GiB 波动，free 在两次 dry-run 之间**持续下降**
  （2.13 → 1.61 → 1.55 → 1.43GiB，30 秒间隔），无大进程驻留（WindowServer 0.4GB 为最大）。
  此状态下 30B 的 DMoE（私有 ~1.6GiB + arena 300MiB + reserve 512MiB ≈ 2.4GiB）不可行，
  classic ncmoe 的可行性也随 free 下降而边缘化。**G5 运行时验证（trace 落盘、播种、命中率
  A/B）顺延至重启恢复工作集后**——协议第 4 条（专用空闲机器）与可复现性要求在此环境下
  无法满足。已交付的 0127 补丁、工具与文档不受影响（编译、93/93 序列、休眠冒烟均已完成）。
  **（复发记录，12-21 午后）**：重启恢复数小时后工作集再次退化——free 1.37 GiB、
  `inUseVidMemory` 1.06 GiB（桌面应用）、`orphanedReusableVidMemory` 1.56 GiB；
  30B DMoE 全候选被拒（private 1.6~2.2 GiB + arena 下限 > free，降 reserve 亦不可行，
  `PLAN_UNSUPPORTED / NO_SAFE_FALLBACK`）。G1-P2 的 A/B 因此顺延——只有重启能恢复，
  届时按本协议补交错轮。
  **（第二次复发，12-21 傍晚，重启后约 2.5 小时）**：G1-P2 A/B 完成后的干净窗口
  （free 3.64 GiB）在约 40 分钟内滑落到 2.11 GiB（无驻留服务器，`inUseVidMemory`
  1.25→1.34 GiB 缓涨）；30B DMoE ref/bias 冒烟双臂被拒（required + reserve ≈ 3.0 GiB >
  available 2.5~2.7 GiB）。G4 的运行时门槛（机制证明 + 质量 harness 对照）因此顺延；
  补丁 0129 与 harness 的构建级验证不受影响。复发间隔在缩短（数小时 → 约 2.5 小时），
  提示驱动级泄漏在累积——后续 DMoE 轮次前应即时探测 free 并在轮次中记录。

### 2026-12-21 G5 运行时验证——路由轨迹落盘与画像播种（Qwen3-30B-A3B DMoE，机制验证）

- **五要素**：iMac20,1（i5-10500，64GB）+ RX 570 4GB（gfx803 wave64），macOS 15.8.4，
  重启后约 1~2 小时（无 Parallels、无驻留进程，uptime 记录在案）；引擎 = 309dc3403 + 93 补丁
  （含 0127），`build-static/bin/llama-server`（12-21 09:19 构建）；
  参数 = ctx 2048、`TOSH_AUTO=dmoe`、`TOSH_AUTO_MIN_ARENA_MIB=300`（计划 VALID：
  arena 324 MiB / private 1968 MiB）、`GGML_SCHED_PREFETCH_EXPERTS=1`、`GGML_CPU_NO_REPACK=1`、
  `TOSH_DMOE_STATS=1`、`TOSH_DMOE_STATS_EVERY=64`、`-lv 4`、temp 0、max_tokens 128；
  轮次 = 顺序三次服务器重启（cold → seeded → cold2 方差对照），工具 = `scripts/dmoe-trace-check.py`；
  负载 = 4 条固定 prompt（rewrite_a/rewrite_b/prose/code）+ 32 token 预热。
- **机制证据（引擎日志）**：
  - cold：`I dmoe_init: routing trace on, ... at shutdown`；退出时 stderr
    `routing trace of 367960 routings (dropped 0) written to ...`；
    trace 文件 = 头行 `tosh-dmoe-trace 1 48 128 367960` + 48 层计数行。
  - seeded：`I seed_from_profile: seeded residency scores from /tmp/dmoe-check-cold.trace
    (367960 routings, 5731 experts with heat)`——6144 个 (层, 专家) 中 5731 个有热度。
  - 三轮均有 `I dmoe_init: dynamic residency, 2 slots per layer, decay 0.980, ...`。
- **早期窗口效果（graph 64 统计：resident/promotions/evictions）**：
  cold 73/275/190，cold2 75/272/184，seeded **88/201/107**——seeded 三项全部落在
  cold-vs-cold2 方差带之外（promotions -27%，evictions -43%，resident +13~15 槽）。
  暖 opening window 是真的，且超出运行间噪声。
- **全程命中率持平**：cold 12.85% / seeded 12.93% / cold2 12.93%——符合设计：种子只暖
  opening window，之后让位给实测路由（26020 个 job 远超该窗口）。三轮每请求速度几乎相同
  （11.5~13.7 t/s）。本轮仅为机制验证，不构成性能结论。
- **两个诚实发现**：
  - trace 跨轮**不**字节一致（cold vs cold2 亦不同）：GPU 常驻专家与 host 计算专家的数值
    跨后端不位同，贪心解码下个别 token 翻转使后续路由发散；总数稳定（367960 =
    208912 decode 路由 + 159048 prefill 选择，三轮一致）。trace 是负载+模型指纹，
    不是字节级确定工件；`expert-profile.py` 的 merge 正为此设计。
  - 命中率跨会话波动大（同日早间一轮同配置 cold 测得 5.34%、graph-64 evictions 3；
    本轮 12.85%、evictions ~190）——跨会话比较不可靠，只有同轮相邻时段的对照有效。
- **两个日志陷阱（给后续验证者）**：
  - libllama 的 `LLAMA_LOG_INFO` 映射到 `LOG_LEVEL_TRACE`，默认阈值（`LOG_DEFAULT_LLAMA`
    = INFO = 3）**静默丢弃**——必须 `-lv 4` 才能看到 seed/residency 确认行
    （计划器的 `LOG_INF` 走另一宏、级别不同，不受影响）。
  - 引擎的 stats/trace 行走 `fprintf(stderr)`，不进 `--log-file`（后者只收 `LLAMA_LOG_*`）
    ——采集须同时收两路流。
- **未测**：交错轮次的性能 A/B 轮（本轮为顺序三轮，只验证机制）；阶段二（应用接线、
  出厂画像、首 turn/TTFT A/B）；其他模型；长时间运行下种子让位后的行为。

### 2026-12-21 G1-P2 运行时 A/B——有界准入校准（30B DMoE，机制验证通过，速度为负结果）

- **五要素**：iMac20,1 + RX 570 4GB，macOS 15.8.4，**重启后**（uptime ~25 分钟；
  负载 1.30~1.78，mds_stores 收尾中——非完全空闲，交错轮次使两臂均摊该噪声）；
  引擎 = 309dc3403 + 94 补丁（含 0128）；参数 = ctx 2048、`TOSH_AUTO=dmoe`、
  `TOSH_AUTO_MIN_ARENA_MIB=300`、`GGML_SCHED_PREFETCH_EXPERTS=1`、`GGML_CPU_NO_REPACK=1`、
  `TOSH_DMOE_STATS=1`、`TOSH_DMOE_STATS_EVERY=64`、`-lv 4`、temp 0、max_tokens 256；
  轮次 = 3 对交错（off→on），每轮全新服务器，工具 `scripts/dmoe-calib-ab.py`；
  负载 = 4 条固定 prompt（rewrite_a/rewrite_b/prose/code）× 256 tok + 32 tok 预热。
- **结果（引擎日志 print_timing 为计时源，tg 中位数 tok/s）**：

  | 轮 | off（槽/层） | on（槽/层） | off 命中 | on 命中 | 备注 |
  |---|---|---|---|---|---|
  | r1 | 15.69（8） | 15.64（8） | 33.40% | 33.42% | 干净对：on -0.3%（噪声） |
  | r2 | 15.59（8） | 15.61（8） | 32.82% | 33.12% | 干净对：on +0.1%（噪声） |
  | r3 | 14.36（8） | 13.40（**4**） | 33.30% | 21.46% | **混淆**：计划器给 on 臂降了槽位 |

  汇总中位数：off 15.59 vs on 15.61（+0.1%）。**两个干净对上无可测速度效应。**
- **正确性门槛（基线相对，非严格一致——DMoE 驻留依赖策略线程时序，同配置两轮本就可能分叉）**：
  rewrite_a/rewrite_b/prose 六轮逐字节一致；code 在 off-vs-off 也于字符 ~221 处分叉
  （固有噪声带），on-vs-off 最早分叉 221（从不更早）→ **在固有带内**。
- **校准行为（on 臂，引擎日志）**：r1 轨迹 1.80→2.07（首窗 churn：170us/命中 > 省 124us）
  →1.76→1.50（缓存变暖后回落）；r2 类似，止于 1.50；r3 一路 1.80→1.11（但其计划被降为
  4 槽，轨迹不可归因于校准本身）。每轮 3 次改动、全部有日志行、未触顶（max 8）、未冻结。
  **闭环行为合理：它确认了静态默认值（1.8）已接近平衡点，而非改进它。**
- **裁定：速度负结果**。默认参数下无收益（±0.3% 内），无正确性回归，机制验证通过。
  维持默认关（现状）。Strata 同族规则的 +10~42% 未在此复现——机制不同：其 pcie-frac
  调的是层分割 decode 的 CPU/GPU 工作分担，本补丁调的是 4GB 卡上 8 槽/层缓存的准入阈值，
  而该缓存已覆盖 ~33% 路由。
- **附带发现（影响一切 DMoE 测量的可复现性）**：计划器在运行间**漂变**——同一模型/参数下
  8 槽/层（本轮 5 次）与 4 槽/层（r3-on）交替出现，取决于计划时刻的可用显存；G5 会话
  （显存退化期）为 2 槽/层、命中 12.85%，本轮为 8 槽、命中 ~33%。任何 DMoE 轮次必须
  记录每轮实际的槽/层数，臂间槽位不一致的轮次只能作废（本轮 r3 即此例）。
- **未测**：冻结行为（未触顶，8 次上限未观测到）；prefill 主导负载的 pp 效应（pp 数据在
  案但 r3 受环境漂移污染）；其他模型/负载；稳定计划下的第三个干净对（可复跑补充）。

### 2026-12-21 G4 路由偏置——机制证明 + 速度 A/B（30B DMoE，+49.7% decode）；质量门槛延后

- **五要素**：iMac20,1（i5-10500，64GB）+ RX 570 4GB（gfx803 wave64），macOS 15.8.4，
  **重启后约 1 小时**（干净显存 ~3.0~3.3 GiB，负载 ~2，无驻留进程）；引擎 = 309dc3403 + 95 补丁
  （含 0129），`build-static/bin/llama-server`；参数 = ctx 2048、`TOSH_AUTO=dmoe`、
  `TOSH_AUTO_MIN_ARENA_MIB=300`、reserve 128（`GGML_METAL_VRAM_RESERVE_MB=128`
  `TOSH_AUTO_MIN_RESERVE_MIB=96` `TOSH_AUTO_RESERVE_MIB=128`，作稳定余量；默认 512 经探测亦 VALID）、
  `GGML_SCHED_PREFETCH_EXPERTS=1`、`GGML_CPU_NO_REPACK=1`、temp 0；
  轮次 = 速度 A/B 为 3 对交错（ref→bias），每轮全新服务器；机制冒烟 1 对；
  负载 = 速度 A/B 用 4 条固定 prompt（rewrite_a/rewrite_b/prose/code）× 128 tok；
  工具 = 内联 Python（引擎日志 `print_timing` 为计时源）。
- **机制（冒烟，n=1，`TOSH_DMOE_STATS=1` 退出报告）**：命中率 **30.95% → 82.41%**；
  host 作业 34727 → 8849（÷4）；驻留槽 348/384 → 384/384（满）；uses/promotion 5.4 → 90.9。
  路由偏置（top-k 前给常驻专家的 gate 概率加 prior 质量）按设计工作。
- **速度 A/B（协议级，3 对交错，引擎日志 tg 中位）**：

  | 轮 | ref（t/s） | bias（t/s） |
  |---|---|---|
  | r1 | 16.09 | 24.08 |
  | r2 | 15.35 | 23.10 |
  | r3 | 16.30 | 24.80 |
  | 中位 | **16.09** | **24.08（+49.7%）** |

  bias 三轮全胜、无重叠。pp（n=1 冒烟，仅供参考）：87.87 → 138.38 t/s（+57%）。
  host 专家计算是瓶颈，命中 31%→82% 直接兑换成 decode +49.7%。
- **质量门槛延后（非跳过）**：测试模型是 Qwen3-30B-A3B-**Thinking**-2507——强制思考；
  `enable_thinking=false`（template kwarg）、`--reasoning off`、`--reasoning-budget 0`
  三种关闭方式全部无效（推理涌进内容、答案截断、finish=length）。DMoE 速度 × 思考
  （每题 token ×5-10）→ 有意义样本（每套件 ≥50 题，Strata 规模）需 **>4 小时/臂**，超出干净窗口；
  本地无非思考 30B 变体。**补丁保持 opt-in 默认关**（`TOSH_DMOE_ROUTE_PRIOR=0`，安全），
  门槛待非思考变体（Instruct-2507）或更快机器时补跑——harness（`scripts/quality-gate.py`，
  已 2B 冒烟全绿）与补丁 0129 均已就绪。
- **更正（重要）**：本日下午一度判断"GPU 工作集再次退化、DMoE 计划被拒"——实为冒烟脚本的
  **zsh 词分裂 bug**（`env $BASE $extra` 未分裂 → 整个 BASE 串当成单个畸形变量 →
  `TOSH_AUTO_MIN_ARENA_MIB=300` 等全部未达服务器 → arena 下限回到模型推导值 1046 →
  required 虚高 → `NO_SAFE_FALLBACK`）。正确 env（探测/Python harness）下计划稳定 VALID，
  重启后环境干净。**教训**：shell 冒烟脚本传 env 必须用 Python subprocess 的 env dict 或
  zsh `${=VAR}` 显式分裂；"环境退化"结论须用正确传参的探测复核（本次即如此翻案）。
- **未测**：质量门槛（延后，见上）；其他 prior 值（仅 0.05）；其他模型/负载；偏置下长会话
  稳定性；pp 的协议级 A/B（仅 n=1 冒烟）；reserve 512 下的实际加载运行（仅探测 VALID）。
