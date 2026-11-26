# VNNI2 + BRGEMM 投影算子实验

普通 `MatMul`、QKV `MatMul3` 和通用 `MatMulAdd` 共用一个开关，权重布局沿用 O projection 的方案。混合轮次里，连续、至少 8 行的 prefill 用 AMX-FP16 BRGEMM，FP32 累加后转回 FP16。纯 decode 和短 prefill 用 AVX512-FP16。AVX512 的 1、2、3 行微内核每次拆一对 K 权重，在行组内复用，并保留每行原本的 K 累加顺序。两条路径共用一份 VNNI2 权重。 [O projection 的共享 VNNI2 布局](oproj_amx_avx_shared_vnni2.md)

普通 `MatMul` 按调度器的 prefill 前缀和 decode 后缀切分。仅消费 lift 行的 `MatMul` 使用原路径。QKV 按完整 head 分工，行映射提供原始 token 和 cache 位置。各 worker 在本地 scratch 完成投影，再将 K/V 写入相应 cache slot、对 Q/K 执行原有 norm 和 RoPE。相邻 token 能共享 GEMM，cache 中的 batch stride 和 sequence offset 仍按原映射处理。

通用 `MatMulAdd` 同步切分输入、残差和输出。AMX 在 FP32 epilogue 中加残差，AVX512 延续从 FP16 残差开始累加的语义。稠密 down 在当前 Qwen3-Coder 图中没有接入，基准直接构造算子运行。

`ELLM_AMX_PROJECTIONS` 是唯一的投影开关。默认值 `1` 在 AMX-FP16 CPU 上启用普通 MatMul、QKV 和 MatMulAdd，包括 O projection 的 shared-mixed 路径。设为 `all` 会额外启用 compact MoE expert，设为 `0` 切回原路径。缺少 AMX-FP16 时使用原布局。

## 算子实测

Intel Xeon 6982P-C，release 构建，worker 实际执行 AMX-FP16。每个算子用独立权重和输出，按同一批输入交替运行原 AVX512 与共享路径。表中单位为 µs，数值按“原 AVX512 → 实验路径”表示。计时包含 worker barrier，排除权重打包和线程启动，每组取 49 次的中位数。三轮独立执行，再对各轮中位数取中位数。权重为合成数据，dense gate 和 up 使用相同形状及随机种子，二者的快慢差异可视为测量波动。纯 decode 与所有混合轮次的 decode 输出逐位一致。普通 `MatMul` 和 `MatMulAdd` 的 AMX 有效行与 FP32 参考值抽样对齐。QKV 对照 Q、K、V 全量输出，包括已有 cache 位置和未使用的 slot。

| 算子 N × K | Worker | Decode 1 | Decode 3 | Prefill 8 + decode 1 | Prefill 32 + decode 3 | Prefill 32 |
|---|---:|---:|---:|---:|---:|---:|
| QKV 5120 × 2048 | 1 | 722.2 → 898.8 | 2043.1 → 1014.5 | 6047.8 → 1619.8 | 23121.8 → 2584.3 | 8092.7 → 2112.8 |
| QKV 5120 × 2048 | 12 | 150.1 → 150.2 | 337.8 → 152.5 | 974.3 → 246.5 | 2553.1 → 307.8 | 1253.5 → 409.7 |
| Router 128 × 2048 | 1 | 11.8 → 15.2 | 14.5 → 15.4 | 33.2 → 34.4 | 122.3 → 56.2 | 111.5 → 45.9 |
| Router 128 × 2048 | 12 | 32.0 → 29.7 | 33.1 → 30.0 | 37.2 → 40.8 | 43.2 → 49.5 | 43.2 → 44.6 |
| Dense gate 6144 × 2048 | 1 | 863.6 → 1061.3 | 868.3 → 1153.3 | 2705.6 → 2067.5 | 11010.5 → 2646.8 | 9754.5 → 1471.9 |
| Dense gate 6144 × 2048 | 12 | 158.1 → 162.3 | 172.7 → 198.1 | 339.4 → 212.2 | 1186.8 → 251.4 | 1083.1 → 165.4 |
| Dense up 6144 × 2048 | 1 | 861.9 → 1007.1 | 867.9 → 1157.4 | 2677.0 → 2056.4 | 11016.0 → 2667.4 | 9439.7 → 1470.2 |
| Dense up 6144 × 2048 | 12 | 156.7 → 159.9 | 182.7 → 203.2 | 443.4 → 367.6 | 1311.7 → 455.3 | 1538.2 → 278.3 |
| Dense down 2048 × 6144 | 1 | 881.6 → 1042.2 | 920.0 → 1192.4 | 2733.4 → 2127.8 | 10609.1 → 2753.1 | 9665.3 → 1540.6 |
| Dense down 2048 × 6144 | 12 | 192.1 → 221.3 | 170.8 → 169.9 | 471.1 → 396.5 | 1234.5 → 570.6 | 1608.2 → 320.5 |

[首轮日志](../target/projection-amx-ab/combined-release.log) · [第二轮日志](../target/projection-amx-ab/combined-round-2.log) · [第三轮日志](../target/projection-amx-ab/combined-round-3.log)

大投影的收益集中在 prefill。单行 decode 虽然仍用 AVX512，VNNI2 拆交错和任务粒度会影响时间。128 列的 router 只有两个 64 列 panel，12 个 worker 时原分块可以沿行方向并行，当前 AMX 分块只有两个 worker 做计算。现阶段 router 适合继续用原 AVX512，稠密 gate、up、down 适合按实际混合率和 decode 延迟做进一步 A/B。router 若重新实验，应同时对照路由 TopK，尤其是分数接近的专家。

QKV 是本轮混合批次收益最大的算子。原多 batch 路径逐 token 做 head GEMV，实验路径复用整个连续 prefill 段的权重。纯 decode 的 3 行在同一 head 内也复用了 AVX512 权重，依然按原顺序执行 FP16 FMA。Q/K/V 的 AMX prefill 输出相对原 FP16 路径的相对 L2 误差约为 0.66%，decode 段逐位一致。

运行基准和相关正确性测试。

```bash
cargo test --release --offline --lib benchmark_shared_ -- --ignored --nocapture --test-threads=1
cargo test --offline --lib shared_dense_projections_match_legacy_in_mixed_and_decode
cargo test --offline --lib shared_qkv_mixed_and_decode_match_reference
cargo test --offline --lib qkv_mixed_then_decode_write_only_mapped_cache_rows
ELLM_AMX_PROJECTIONS=1 cargo test --offline --lib tensor::tests::matmul:: -- --test-threads=1
cargo test --offline --lib compact_expert_pipeline_rebuilds_rows_for_smaller_batch
```

## 后续算子的 AMX 切入点

| 算子 | AMX 方案及保留 AVX512 的条件 | 已覆盖的验证 |
|---|---|---|
| MoE gate/up + SiLU | 门槛按每个 expert 的实际路由行数计算。为达到门槛的 expert gather 输入一次，gate/up 共用 A，分别做 VNNI2 BRGEMM 后执行现有 SiLU × up epilogue。小队列用 AVX512。 | compact pipeline 单测先运行混合轮次，再改变 expert 命中并跑纯 decode。AMX 实测见下节。 |
| MoE down + route scale | 优先利用按 expert 连续的 compact 输入行，使用 VNNI2 BRGEMM 后按原顺序执行 route scale 和 scatter。用每个 expert 的 M 分布测 8、16 行交叉点，单行维持 AVX512。 | 同一 compact 单测覆盖 down 的加权结果及 compact 行重建。AMX 实测见下节。 |
| LM head / `MatMulTopK` | 按实际参与采样的 lift 行数判断。通常是单行，维持 AVX512。多会话并发产生足够 lift 行时，才测 AMX vocab panel 和每 worker 局部 TopK，避免物化完整 logits。 | 本轮运行了现有 TopK 算子测试，尚无新增 AMX 基准。 |

Qwen3-Coder 的每个 token 命中 128 个 expert 中的 8 个。即使有 32 个 token，平均也只有 2 行／expert，不能直接复用 dense 的全批次门槛。混合和纯 decode 的比较需要同时记录达到门槛的 expert 数、其覆盖的 token-expert 对，以及 gather/scatter 用时。

本轮测的是算子级延迟和数值。混合批次的真实请求吞吐、整模 token 一致率及 RSS 未测。

## 内核整理与更大数据复测

VNNI2 的 AMX 分流与 tile GEMM 归入 [f16_amx/matmul_vnni2.rs](../src/kernel/x86_64/f16_amx/matmul_vnni2.rs)。FP32 累加的 SIMD fallback 和 FP16 累加的 1/2/3 行微内核归入 [f16_512/matmul_vnni2.rs](../src/kernel/x86_64/f16_512/matmul_vnni2.rs)。Attention 与投影各自保留数据布局和后处理，共用 GEMM 入口。

以下是 12 个 worker 的 release 算子基准。输入和权重为合成数据。每组排除线程启动和权重打包，交替执行原 AVX512 和共享 VNNI2 路径，各取 21 次的中位数。表中单位为 µs。每组还对照 decode 段的逐位一致性。

| 算子 N × K | Decode 8 | Prefill 64 + decode 8 | Prefill 128 + decode 8 | Prefill 128 |
|---|---:|---:|---:|---:|
| QKV 6144 × 4096 | 1538.2 → 471.0 | 12843.7 → 990.2 | 23857.1 → 1600.8 | 8661.6 → 1283.7 |
| Router 256 × 4096 | 66.0 → 62.5 | 174.6 → 118.7 | 309.6 → 237.8 | 282.9 → 206.2 |
| Dense gate 11008 × 4096 | 1619.2 → 1535.0 | 10560.3 → 2244.6 | 16694.1 → 3252.4 | 15476.6 → 2229.1 |
| Dense up 11008 × 4096 | 1197.8 → 1003.8 | 10623.0 → 2218.4 | 16863.6 → 3205.7 | 15295.7 → 2209.0 |
| Dense down 4096 × 11008 | 1315.3 → 1219.3 | 11104.7 → 2837.2 | 18098.5 → 4308.1 | 16645.7 → 3120.9 |

全量库测试通过 334 项，13 项标记为忽略。另显式运行 AMX tile 与 AVX512 K 尾部的对齐测试，并开启统一开关运行 6 项 Tensor 入口测试，均通过。 [大规模基准原始日志](../target/projection-amx-ab/large-vnni2.log)

```bash
cargo test --offline --lib -- --test-threads=1
cargo test --release --offline --lib benchmark_shared_large_projections -- --ignored --nocapture
```

## 当前模型图的新增候选

- **MoE expert down 优先验证。** 旧 compact 单层记录里 gate/up 与 down 分别约 22.05 ms 和 13.16 ms，合计占该次单层测量约 99.6%。Down 已有按 expert 连续的 compact 输入，可先验证 AMX。当前 gate/up 与 down 的 token 宏块都是 3 行。AMX 需要在生成任务时按 expert 的实际路由行数合并块，先测 8、16、32 行，再用实际路由分布决定门槛。小组继续用 AVX512。计时应包含 route scale 和输出 scatter。 [已有单层数据](../target/moe-prefill-ab/results.json) · [MoE 分块配置](../src/transformer/sparse_moe/layer.rs#L165)
- **MoE expert gate/up 第二。** 对行数达标的 expert 一次 gather，复用输入跑两次 BRGEMM，再完成 SiLU × up。比较时计入 gather 和 epilogue，少行路由保留融合 AVX512 内核。Qwen3-Coder 的 128 experts × top-8 路由意味着 32、128 个 token 分别平均提供 2、8 行／expert，实际覆盖率取决于路由分布。 [Gate/up 工作分配](../src/operators/expert/expert_matmul_silu_mul_matmul.rs#L438)
- **长上下文 GQA8 decode 可单独试。** Prefill attention 已有 BRGEMM。单 token 的 GQA8 路径把共享同一 K/V head 的 8 个 query heads 交给 AVX512。把 8 个 head 堆成 GEMM 的 M 维，可分别做 QK、逐 head softmax、PV。比较应计入 K/V 打包与 cache 追加成本，按 KV 长度扫交叉点。短上下文和单 query head 继续用 AVX512。 [GQA8 内核入口](../src/operators/attention/compute.rs#L185)
- **LM head 优先级较低。** MatMulTopK 按 lift 行数算 logits。多请求同时采样形成足够多的行时，可测试 AMX vocab panel 接每 worker 的局部 TopK。单行继续用 AVX512。使用 sigmoid router 的模型也可测试 MatMulSigmoid，先看窄输出的任务并行度。 [LM head 行数](../src/operators/operator.rs#L194) · [Sigmoid router](../src/transformer/sparse_moe/router_sigmoid.rs#L57)

GQA8 decode、LM head 和 sigmoid router 的 AMX 路径还未实现。

## MoE expert gate/up 和 down 实测

设置 `ELLM_AMX_PROJECTIONS=all` 可开启两个 compact expert 算子的共享 VNNI2 路径。默认关闭。每份权重仅保存一个打包版本。算子按 expert 将 compact 路由切成最多 32 行一块，至少 8 个连续 prefill 行才用 AMX。混排的 decode 行和较短的 prefill 段走 AVX512，行序与原 compact 布局一致。缺少硬件能力、输入使用旧的非 compact 布局或算子只消费 lift 行时，沿用原路径。

Gate/up 以输出列 panel 为任务单位 gather 输入，同一份 gather 结果供 gate 和 up 使用，复用现有 SiLU × up。Down 直接读取连续的 compact 激活，GEMM 后应用原 route score。两个算子之间保留 FP16 激活格式。

基准用 Qwen3-Coder 的 128 experts、top-8、hidden 2048、intermediate 768，合成均衡路由和 12 个 worker。每组交替执行原 AVX512 和共享路径，各取 21 次中位数。计时包含任务分配、gather、epilogue 和 worker 同步，排除 routing、权重打包和线程启动。

| Prefill + decode | AMX 路由行 | Gate/up，ms | Down，ms |
|---|---:|---:|---:|
| 0 + 1 | 0 | 0.303 → 0.312 | 0.165 → 0.178 |
| 0 + 8 | 0 | 2.472 → 3.068 | 1.315 → 1.503 |
| 64 + 8 | 0 | 10.326 → 9.803 | 6.047 → 4.917 |
| 128 + 8 | 1024 | 12.381 → 7.181 | 8.944 → 4.921 |
| 256 + 8 | 2048 | 16.914 → 7.741 | 11.920 → 4.125 |
| 256 + 0 | 2048 | 15.476 → 6.986 | 11.438 → 3.664 |

箭头右侧为共享 VNNI2 路径。256 prefill + 8 decode 时，gate/up 约快 2.18 倍，down 约快 2.89 倍。64 prefill 的均衡路由每个 expert 只有 4 行 prefill，两条算子都用 AVX512。纯 decode 的布局与调度开销仍可见，开关保留为默认关闭。 [原始基准日志](../target/moe-expert-amx/verified.log)

混排路由单测包含同一 expert 内交错的 prefill/decode、多个 32 行块、非活跃输出保护和加权数值抽查。所有测试及基准中，AVX512 路由的结果与原路径逐位一致。AMX 路由用 FP32 GEMM 配合原 FP16 epilogue 抽样校验。基准采用均衡且按 token 顺序入队的合成路由，真实路由的 AMX 覆盖率及整模吞吐尚未测量。

Expert 测试组通过 49 项。启用开关的全量库测试有 334 项通过，现有 AVX512 RMSNorm + RoPE 单测有一处 1 ULP 差异，关闭 MoE 开关单独运行也可复现。 [Expert 测试日志](../target/moe-expert-amx/expert-tests.log) · [关闭开关的 RMSNorm + RoPE 测试日志](../target/moe-expert-amx/rms-baseline.log)

```bash
ELLM_AMX_PROJECTIONS=all cargo test --offline --lib -- --test-threads=1
cargo test --release --offline --lib benchmark_shared_expert_projections -- --ignored --nocapture
```

### 与 SGLang CPU MoE 对照

SGLang v0.5.2 的 CPU fused MoE 将路由按 expert 分块，gate/up 使用同一份 gather 输入并直接写出 SiLU × up 的结果。激活保留 expert 排序，down 可直接连续读。Down 后乘 route score 时顺便写回 token/top-k 顺序，再做 reduce。eLLM 已经实现了 gate/up 共用输入和 down 连续读取，当下仍沿用 compact 输出及现有 merge。 [SGLang CPU MoE 源码](https://github.com/sgl-project/sglang/blob/v0.5.2/sgl-kernel/csrc/cpu/moe.cpp)

该版本的 routed expert 路径把全批次的平均路由行数 M × top-k ÷ E 交给 BRGEMM 选择函数，小批路径调用 tinyGEMM。eLLM 在每个 expert 内按连续 prefill 段选择内核，仍保留混合轮次中 decode 的 FP16 累加。SGLang 的 down epilogue 在 FP32 中乘分数再转换，eLLM 保留现有 FP16 路由乘法。两边的数值与阈值需要各自测量。 [SGLang CPU MoE 源码](https://github.com/sgl-project/sglang/blob/v0.5.2/sgl-kernel/csrc/cpu/moe.cpp) · [SGLang CPU RFC](https://github.com/sgl-project/sglang/issues/2807)

本地最直接的实验是给共享 VNNI2 的小行数 gate/up 加一个融合 AVX512 内核。同一遍 K 循环更新 gate 和 up，随后直接做 SiLU × up，省掉两次通用投影的独立遍历和临时输出往返。先用纯 decode 1/8 行以及 64 prefill + 8 decode 校验收益，再看大混合批次。本轮已经实现，复测见下节。

### AVX512 decode 内核复用

普通 MatMul、QKV、O projection、通用 MatMulAdd 和 expert down 的共享 VNNI2 路径复用同一个 1/2/3 行 FP16 AVX512 投影微内核。路由器作为 MatMul 的调用方也走该路径。权重拆交错与一对 K 的两次 FP16 FMA 由公共函数提供；残差初始化、Q/K norm 与 RoPE、route score 仍按各使用方的顺序处理。旧 AVX512 布局的算子继续使用相应的 matmul_block 或 head GEMV。LM head 使用已有 matmul_block 和 TopK 后处理，attention 用已有 flash attention / GQA8 内核。

Expert gate/up 的共享 VNNI2 小行数路径改为融合 AVX512。按路由表直接读 token-major 输入，同一遍 K 循环将输入广播同时用于 gate 和 up。SiLU × up 在寄存器里完成，按原 compact 行序直接写回。它复用普通共享投影的拆交错和 FP16 FMA，以及旧 gate/up 的 SiLU 后处理。AMX 行依旧以原 epilogue 处理。 [VNNI2 微内核](../src/kernel/x86_64/f16_512/matmul_vnni2.rs) · [Expert gate/up 分流](../src/operators/expert/expert_matmul_silu_mul_matmul.rs)

复测覆盖普通投影、QKV、O projection 和 MoE expert，沿用原测试尺寸，AVX512 输出继续逐位对照原路径。下表为 12 worker 的 MoE 单算子耗时。每次测量内交替执行旧路径和共享路径，单位 ms。

| Prefill + decode | Gate/up 原 AVX512 → 共享融合 | Down 原 AVX512 → 共享 |
|---|---:|---:|
| 0 + 1 | 0.344 → 0.394 | 0.178 → 0.192 |
| 0 + 8 | 3.387 → 4.055 | 1.285 → 1.499 |
| 64 + 8 | 10.581 → 8.092 | 5.805 → 4.979 |
| 128 + 8 | 12.141 → 6.978 | 9.509 → 6.538 |
| 256 + 8 | 15.756 → 7.825 | 11.761 → 4.661 |

在这轮测量中，8 行纯 decode 的 gate/up 和 down 共享路径仍分别慢约 20% 和 17%，共用内核后仍有 VNNI2 重排与任务开销。开关维持原默认值。历史轮次的绝对延迟有波动，表格仅比较本轮同批 A/B。全量库测试 336 项通过，启用 MoE 开关的 expert 组 49 项通过。 [共享路径基准](../target/avx-decode-reuse/shared.log) · [O projection 基准](../target/avx-decode-reuse/oproj.log)

#### 三轮复测

每轮各取 21 次执行的中位数，再取三轮中位数。单位 ms，箭头右边为当前共享路径。路由、权重尺寸和 worker 数与前表相同。

| Prefill + decode | Gate/up 原 AVX512 → 共享融合 | Down 原 AVX512 → 共享 |
|---|---:|---:|
| 0 + 1 | 0.313 → 0.331 | 0.163 → 0.172 |
| 0 + 8 | 2.575 → 2.929 | 1.323 → 1.532 |
| 64 + 8 | 10.661 → 8.012 | 5.745 → 5.039 |
| 128 + 8 | 12.414 → 7.098 | 9.031 → 3.847 |
| 256 + 8 | 15.896 → 7.616 | 11.510 → 4.161 |
| 256 + 0 | 15.254 → 6.968 | 12.802 → 3.797 |

[原 AVX512 与共享路径的三轮原始日志](../target/avx-decode-reuse/recheck/)

另在临时实验构建里交替运行相同 VNNI2 权重布局和路由的两种 gate/up，仅切换 AVX512 小行路径是否融合。该比较未修改工作区算子代码。单位 ms，表中是各轮中位数的中位数。

| Prefill + decode | 共享 VNNI2 两次投影 | 共享 VNNI2 融合 | 延迟变化 |
|---|---:|---:|---:|
| 0 + 1 | 0.382 | 0.400 | +4.8% |
| 0 + 8 | 4.353 | 3.181 | -26.9% |
| 64 + 8 | 9.871 | 7.683 | -22.2% |
| 128 + 8 | 7.028 | 6.844 | -2.6% |
| 256 + 8 | 7.608 | 7.383 | -3.0% |
| 256 + 0 | 6.859 | 6.965 | +1.5% |

纯 prefill 256 行全部走 AMX，是这组 AVX512 分流的对照。每次运行仍检查 AVX512 路由的逐位一致性。 [融合对照三轮日志](../target/avx-decode-reuse/recheck/)
