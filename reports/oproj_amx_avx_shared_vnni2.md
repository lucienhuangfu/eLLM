# O projection 共用 VNNI2 权重的性能考量

eLLM 的 O projection 将 attention 的输出投影回模型隐藏维度，并加上残差。Qwen3-Coder-30B 单层权重为 2048 × 4096 个 FP16 元素，每份打包权重占 16 MiB。共享方案只保留一份 VNNI2 权重。原 `shared` 模式在纯 prefill 达到门槛时走 AMX FP16，在 decode、短 prefill 和混合轮次走 AVX-512 FP16。AMX 侧按现有逻辑使用 FP32 累加，AVX-512 侧保留 FP16 累加。

## 布局如何影响分块

VNNI2 把每个输出列相邻的两个 K 元素交错存储。例如两个输出列的顺序为 `k0n0, k1n0, k0n1, k1n1`。旧 AVX-512 布局把同一 K 的输出列连续存储，顺序为 `k0n0, k0n1, k1n0, k1n1`。共享路径的 AVX-512 需要在寄存器中拆开交错权重，再按原 K 顺序做 FP16 FMA。

| 项目 | 原 AVX-512 路径 | 当前共享 VNNI2 的 AVX-512 路径 |
|---|---|---|
| worker 分工 | 3 个输入行 × 256 个输出列 | 每个任务负责 64 个输出列 |
| 归约与微内核 | K 每 128 项分块，块内用 32 列微内核 | 每行按 32 列计算，每组扫完整个 K |
| 多行权重复用 | 一次加载权重，供最多三行使用 | 逐行加载并拆开权重 |

当前共享内核绕过了原来的多级分块。三行权重复用取决于微内核的循环顺序，VNNI2 布局同样可以支持。多行时，现在的内核会给每行各执行一遍权重加载和拆交错。权重数据可能还在 CPU 缓存里，重复开销仍包括加载和重排指令。单 token 只有一行，主要差别是拆交错成本和输出列任务粒度。旧路径在 2048 个输出列上有 8 个任务，共享路径有 32 个任务，因此用 12 个 worker 的比较也包含任务切分差异。

[旧 AVX-512 分块](../src/operators/matmul/matmul_add.rs#L236) · [共享 VNNI2 内核](../src/kernel/x86_64/f16_amx/prefill_projection.rs#L140)

## 整模实测

单请求，21 个输入 token，12 个 worker，贪心生成 48 个 token。每组一轮，attention 后端相同，切换的是 O projection。

| O projection 路径 | 首 token | 首 token 后平均延迟 | 生成阶段 RSS |
|---|---:|---:|---:|
| 纯 AVX-512 FP16 | 334 ms | 112.91 ms/token | 57.06 GiB |
| AMX prefill + AVX-512 decode，双布局 | 350 ms | 110.32 ms/token | 57.79 GiB |
| AMX prefill + AVX-512 decode，共用 VNNI2 | 352 ms | 113.17 ms/token | 57.06 GiB |

共享 VNNI2 比双布局省约 752 MiB，两种 AMX 方案生成的 48 个 token ID 完全一致。纯 AVX-512 从第 47 个 token 开始出现差异。单行算子测试中，两种 AVX-512 布局的 2048 个输出逐位一致。整模数据只覆盖一次短提示词运行。目前还没有单独量化多行权重复用丢失带来的开销。

[纯 AVX-512 数据](../target/oproj-shared-ab/avx-result.json) · [双布局和共享布局数据](../target/oproj-shared-ab/result.json) · [单行基准](../src/kernel/x86_64/f16_amx/projection_benchmark.rs#L149)

## 后续验证

共享布局可以保留为可选路径。恢复多行复用时，可以让共享内核每次加载并拆开一对 K 权重，给最多三个输入行各做一次 FP16 累加，保留每行原有的残差初始化与 K 累加顺序。用相同的输出列任务粒度比较两种 AVX-512 布局，可以减少 worker 分工对结果的影响。分别测单行、两到三行 decode、混合轮次和较长 prefill，并验证 lift index 对应的输入行、残差行和输出行一致。

## 整批混合 AMX 复测

基准里的 `shared-fused` 让混合轮次的连续 token 行共用一次 AMX GEMM。当同时有 prefill 和 decode，且实际 token 总行数至少为 8，就用 FP32 累加后加残差并转回 FP16。纯 decode、未达门槛的轮次和仅消费 lift 行的 O projection 走 AVX512。原 `shared` 模式可做混合整批 AVX512 的对照。`shared-mixed` 是 AMX-FP16 CPU 上的默认模式。它只调度一次 O projection，每个 worker 在同一次调用中处理自己的输出列，先算达到门槛的 AMX prefill 段，再算 AVX512 decode 段。两段写入不同的行，段间没有额外的 worker barrier。线上只使用统一的 `ELLM_AMX_PROJECTIONS`，设为 `0` 可切回旧 AVX512 路径。整批混合 AMX 留在对照基准中。

基准用 2048 × 4096 的 FP16 权重，表中数值是 49 次 release 算子运行的中位数，单位 µs，包含 worker 同步。旧布局 64 列一栏只调整原 AVX512 的输出列宏块，由 256 缩到 64，作为 worker 粒度对照。分段模式与整批混合 AMX 模式的 AVX512 部分在最多三行间复用拆开的权重，原共享模式逐行拆权重。

| Prefill + decode | Worker | 原 AVX512 | 旧共享 | 分段 AMX | 整批混合 AMX | 原布局 64 列 |
|---|---:|---:|---:|---:|---:|---:|
| 0 + 1 | 1 | 591.4 | 780.4 | 588.7 | 744.0 | 586.1 |
| 0 + 3 | 1 | 670.9 | 1432.0 | 646.7 | 884.3 | 640.9 |
| 0 + 8 | 1 | 1933.1 | 3024.4 | 1554.3 | 1556.8 | 1895.3 |
| 7 + 1 | 1 | 1978.2 | 3065.3 | 1640.3 | 844.7 | 1953.1 |
| 8 + 1 | 1 | 1958.8 | 3409.1 | 1574.4 | 840.7 | 1957.9 |
| 32 + 3 | 1 | 7687.2 | 11813.7 | 2394.1 | 1975.4 | 7805.0 |
| 128 + 8 | 1 | 29172.3 | 43480.6 | 6510.3 | 5163.3 | 29636.6 |
| 0 + 1 | 12 | 171.8 | 163.0 | 171.7 | 164.2 | 140.9 |
| 0 + 3 | 12 | 131.2 | 195.7 | 131.3 | 142.8 | 115.2 |
| 0 + 8 | 12 | 375.4 | 376.9 | 260.8 | 257.2 | 372.2 |
| 7 + 1 | 12 | 289.1 | 343.4 | 225.9 | 171.0 | 279.7 |
| 8 + 1 | 12 | 303.6 | 381.4 | 259.4 | 179.8 | 313.3 |
| 32 + 3 | 12 | 814.0 | 1157.1 | 258.2 | 266.4 | 823.4 |
| 128 + 8 | 12 | 3063.5 | 4254.8 | 756.4 | 733.9 | 3045.7 |

12 worker 下，7 prefill + 1 decode 是整批 AMX 能达到门槛、分段 AMX 达不到门槛的例子，171 µs 对 226 µs。32 + 3 时整批 AMX 为 266 µs，分段为 258 µs，两者接近。合并一批后的 tile 尾块和分组大小也会影响延迟。 [最终基准日志](../target/oproj-fused-ab/timing.log)

首轮的 12 worker 纯 decode 8 行对照中，原共享内核逐行加载并拆交错要 358 µs。在相同 VNNI2 权重和 64 列任务粒度下，换成三行复用后约 248 µs。单行没有跨行复用空间，VNNI2 仍须额外拆交错，但更多列任务也可能让更多 worker 同时处理，所以单行结果随 worker 数变化。原整模表只采了一轮短请求，其每 token 延迟差无法单独归因给这个内核。 [首轮逐行 fallback 对照](../target/oproj-fused-ab/rowwise-fallback.log)

纯 decode 和 lift 行在各路径间逐位一致。整批混合 AMX 的输出按 FP32 参考抽查，混合里的 decode 数值可以与 AVX512 不同。基准测量的是 O projection 算子延迟，整模混合吞吐和生成序列尚未复测。

```bash
cargo test --offline --lib o_projection_fused_mixed_preserves_decode_only_and_lifted_rows
cargo test --release --offline --lib benchmark_o_projection_fused_mixed -- --ignored --nocapture
```
