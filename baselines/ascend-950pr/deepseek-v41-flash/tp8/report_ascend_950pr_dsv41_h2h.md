# DeepSeek-V4.1-Flash on 8× Huawei Ascend 950PR — Evalith Formal Verification & Head-to-Head Report (`zstep` vs `vllm-ascend`)

> [!IMPORTANT]
> **Verdict**:
> - **`zstep` (`triton-mhc` over `02cea5c`)**: **ACCEPTED** — **7/7** Evalith fail-stop correctness, 4K/32K long-context needle recall, and APC checkpoint recall gates **PASS** (98.7%–99.5% APC hit rate; 32K warm recall **48.2×** faster than cold: `14.45s → 0.30s`).
> - **`vllm-ascend` (`v0.30.0-a5-at625x2`, ephemeral `ALLGATHER` shim)**: **4/7** gates PASS on full suite (**FAILS 3/3 APC gates** with `0%` hit rate in `DP=2` due to lack of prefix-aware DP routing; stock `v0.32.0rc1-a5` and `v0.30.0-a5-at625x2` cannot boot out-of-the-box on `2×4 UB + SYS` hardware without patching `moe_comm_policy`).
> - **Speed Summary**:
>   - On **32K Long-Context 90% APC (`l32k_apc90`)**, `zstep` (`triton-mhc-rope`, Run `b022f24f6e`) **crushes `vllm-ascend` by 2.26× Output TPS** (`111.8 tok/s` vs `49.4 tok/s`), **4.23× lower TTFT** (`1766.5 ms` vs `7464.2 ms`), and **lower TPOT** (`10.85 ms` vs `11.35 ms`).
>   - Across all 6 tiers, our fused **Triton-Ascend `mhc_sinkhorn` + `mhc_pre_rmsnorm` + 1D `mhc_post` + `rope_64`** kernels boosted `zstep` by **+34.1% to +66.1%** over `02cea5c` (`b1: 57.0 → 94.7 tok/s`, `c10: 340.6 → 473.5 tok/s`, `c32: 706.2 → 964.0 tok/s`, `c64: 965.0 → 1293.9 tok/s`, `l4k: 106.8 → 166.6 tok/s`, `l32k_apc90: 80.1 → 111.8 tok/s`), bringing `b1` within **13%** of `vllm-ascend` (`94.7` vs `109.0 tok/s`) with **1.22× lower TTFT** (`112.5 ms` vs `137.8 ms`) and **2.25× lower `c64` p99 ITL** (`163.6 ms` vs `367.5 ms`).

---

## 1. Test Environment & Configuration (Sanitized)

| Item | Specification |
|---|---|
| **Hardware** | 8× Huawei Ascend 950PR (`Ascend950PR_957c` / `dav_3510`), 80 GiB HBM/card (640 GiB total) |
| **Interconnect Topology** | Dual 4-card full-mesh UB islands (`NPU 0..3` on NUMA 0, `NPU 4..7` on NUMA 1) connected via cross-socket `SYS` (PCIe/UPI) |
| **Software Stack** | CANN `9.2.1`, PyTorch + `torch_npu`, Triton-Ascend |
| **Model** | `deepseek-ai/DeepSeek-V4.1-Flash` (40 layers, 384 routed experts top-8 W4A8-MXFP4, shared expert + dense FP8, MLA C4/C128 + SWA-128, 2-layer Engram, DSpark K=4) |
| **Parallelism** | `DP=2 × TP=4 + EP=8` (each TP=4 replica strictly inside a 4-card UB island) |
| **`zstep` Config** | `zstep 02cea5c` + Triton-Ascend `mhc_sinkhorn_4x4`; zero-config boot (`--max-model-len 65536 --max-seqs 64 --max-prefill-chunk 1024 --num-kv-pages 1024 --speculative-method dspark --num-speculative-tokens 4 --enable-prefix-caching`); 136 NPUGraphs (`dec=48, ver=88`), HBM Engram (`48M` rows/table), `3.81 GiB` HBM free |
| **`vllm-ascend` Config** | `vllm-ascend:v0.30.0-a5-at625x2` (with pre-installed A5 DSL `ops` package) + ephemeral container patch `MoECommPolicy.ALLGATHER`; `--data-parallel-size 2 --tensor-parallel-size 4 --enable-expert-parallel --max-model-len 65536 --max-num-batched-tokens 2048 --max-num-seqs 64 --gpu-memory-utilization 0.80 --quantization deepseek_v4_fp8 --engram-config cpu_offload+dp_shm --enable-prefix-caching --compilation-config FULL_DECODE_ONLY --speculative-config dspark:4 --additional-config multistream_overlap_shared_expert=true,enable_fused_mc2=0` |
| **Judge** | `evalith` (`suite: dsv41_ascend_950pr_h2h`, 7 fail-stop gates + 6 serving scenarios) |

> [!NOTE]
> **Stock `vllm-ascend` Deployment Blockers Observed on `2×4 UB + SYS` 8×950PR**:
> 1. `v0.32.0rc1-a5` / `v0.30.0-a5-at625x2` (`DP=8 × TP=1 + EP=8`): crashes with `aclnnMoeDistributeDispatchV4 error 561000` (hardcoded `MC2` assumes 8-card full-mesh UB).
> 2. `v0.32.0rc1-a5` (`TP=8`, no EP): crashes in `w8a8_mxfp8.py:784` (`shape '[5120, 4, 2]' is invalid`, odd scale group `2304/8/32 = 9`).
> 3. `v0.32.0rc1-a5` (`DP=2 × TP=4`, no EP): crashes in `w4a8_mxfp4.py:304` (`shape '[384, 5120, 4, 2]' is invalid`, odd scale group `1152/4/32 = 9`).
> 4. `v0.32.0rc1-a5` (`DP=2 × TP=4 + EP=8 + ALLGATHER`): crashes with `ModuleNotFoundError: No module named 'ops'` (missing external A5 DSL operator package).
> 5. `v0.30.0-a5-at625x2` (`DP=2 × TP=4 + EP=8 + ALLGATHER`, `util=0.90`, `chunk=4096`): hits `EL0004` OOM on 4K prefill; lowering to `util=0.80`, `chunk=2048` succeeded on the 4 cold gates and 6 serving scenarios.

---

## 2. End-to-End Correctness, Long-Context Needle Recall & APC Gates

| Evalith Gate | `zstep` (`triton-mhc`, Run `8ee7334515`) | `vllm-ascend` (`v0.30.0-a5-at625x2`, strict run) | Comparison |
|---|---|---|---|
| `greedy_math` (`37×43 = 1591`) | **PASS** (`0.13s`, 17 tok) | **PASS** (`0.46s`, 43 tok) | `zstep` **3.5×** faster |
| `greedy_factual` (`Paris`) | **PASS** (`0.11s`, 16 tok) | **PASS** (`0.49s`, 42 tok) | `zstep` **4.5×** faster |
| `needle_4k_repeated_cold` (`739184`) | **PASS** (`2.10s`, 4803 tok) | **PASS** (`1.40s`, 4829 tok) | `vllm` 1.50× faster cold |
| `needle_4k_repeated_warm_apc` (`739184`) | **PASS** (`0.28s`, **4736/4797 = 98.7% cached**) | **FAIL** (`1.43s`, **0 cached**) | `zstep` **5.1×** faster warm |
| `needle_32k_long_cold` (`842917`) | **PASS** (`14.45s`, 31897 tok) | **PASS** (`7.12s`, 31923 tok) | `vllm` 2.03× faster cold |
| `needle_32k_long_warm_apc` (`842917`) | **PASS** (`0.30s`, **31744/31889 = 99.5% cached**, **48.2×** speedup) | **FAIL** (`7.15s`, **0 cached**) | `zstep` **23.8×** faster warm |
| `misaligned_concurrent_apc` (`519283`) | **PASS** (`0.28s`, **4864/4909 = 99.1% cached**) | **FAIL** (`1.42s`, **0 cached**) | `zstep` **5.1×** faster warm |
| **Overall Gate Verdict** | **7/7 PASS (`ACCEPTED`)** | **4/7 PASS (`REJECTED` on APC)** | `zstep` passes all fail-stop gates |

---

## 3. Six-Scenario Head-to-Head Serving Matrix

Primary throughput metric is **Output TPS** (`completion_tokens / wall_s`), reported alongside Mean TPOT, Median TTFT, and p99 ITL. (`vllm-ascend` perf matrix was collected with `suite_950pr_dsv41_coldgates.json` after failing the 3 APC gates in the strict suite.)

| Scenario | `zstep 02cea5c` (Run `76e64ef165`) | `zstep #268` (`triton-mhc`, Run `8ee7334515`) | **`zstep` Latest (`triton-mhc-rope`, Run `b022f24f6e`)** | `vllm-ascend` (`v0.30.0-a5-at625x2`, Run `d83c366207`) | Head-to-Head (`zstep` Latest vs `vllm-ascend`) |
|---|---:|---:|---:|---:|---|
| **B1 (`128→256`, C1)** | `57.0 tok/s` (`17.09ms` / `134.6ms` / `45.7ms`) | `73.3 tok/s` (`13.21ms` / `121.1ms` / `35.6ms`) | **`94.7 tok/s`** (`10.16ms` / **`112.5ms`** / `27.6ms`) | `109.0 tok/s` (`8.67ms` / `137.8ms` / `24.3ms`) | `zstep` **1.22× lower TTFT**; within 13% Output TPS |
| **C10 (`128→256`, C10)** | `340.6 tok/s` (`23.80ms` / `934.9ms` / `63.3ms`) | `409.3 tok/s` (`19.41ms` / `896.4ms` / `50.6ms`) | **`473.5 tok/s`** (`16.16ms` / `688.4ms` / `41.7ms`) | `674.6 tok/s` (`12.57ms` / `268.5ms` / `35.3ms`) | `vllm` 1.42× Output TPS |
| **C32 (`128→256`, C32)** | `706.2 tok/s` (`35.27ms` / `1591.0ms` / `86.5ms`) | `820.3 tok/s` (`29.65ms` / `1451.3ms` / `73.0ms`) | **`964.0 tok/s`** (`25.08ms` / `1076.3ms` / `62.6ms`) | `1590.3 tok/s` (`16.19ms` / `634.2ms` / `48.2ms`) | `vllm` 1.65× Output TPS |
| **C64 (`128→256`, C64)** | `965.0 tok/s` (`49.78ms` / `2492.0ms` / `226.7ms`) | `1106.2 tok/s` (`43.54ms` / `2480.2ms` / `197.3ms`) | **`1293.9 tok/s`** (`37.13ms` / `1845.1ms` / **`163.6ms`**) | `2179.8 tok/s` (`23.78ms` / `926.0ms` / `367.5ms`) | `zstep` **2.25× lower p99 ITL**; `vllm` 1.68× Output TPS |
| **L4K (`4096→256`, C4)** | `106.8 tok/s` (`20.39ms` / `3914.4ms` / `53.4ms`) | `122.8 tok/s` (`17.17ms` / `3632.3ms` / `42.6ms`) | **`166.6 tok/s`** (`12.11ms` / `2749.2ms` / **`34.2ms`**) | `228.8 tok/s` (`8.90ms` / `1920.6ms` / `49.2ms`) | `zstep` **1.44× lower p99 ITL**; `vllm` 1.37× Output TPS |
| **L32K APC90 (`32K→256`, C2)** | `80.1 tok/s` (`16.49ms` / `2042.9ms` / `49.0ms`) | `78.4 tok/s` (`16.09ms` / `2167.7ms` / `39.0ms`) | **`111.8 tok/s`** (**`10.85ms`** / **`1766.5ms`** / `30.9ms`) | `49.4 tok/s` (`11.35ms` / `7464.2ms` / `29.2ms`) | **`zstep` WINS 2.26× Output TPS, 4.23× TTFT & faster TPOT!** |

*(Parentheses format: `Mean TPOT / Median TTFT / p99 ITL`.)*

---

## 4. `zstep` Ascend 950PR Optimization Progression

| Milestone | Key Changes | `b1` Output TPS | `c64` Output TPS | Gates |
|---|---|---:|---:|---|
| Baseline (`#257`) | Initial 950PR bring-up (`TP=8`, BF16/W8A8, eager) | `~13.9 tok/s` | `~204.2 tok/s` | Bring-up |
| `#259 + #260` | Native W4A8-MXFP4 `npu_grouped_matmul` (`gmmmxfp4=1`), HBM Engram (`48M` rows/table), 40L NPUGraphs, UB-island `DP=2 × TP=4`, zero-config boot | — | — | 7/7 PASS |
| `#262 + #263` (`02cea5c`) | Fused `npu_swiglu_mx_quant(swiglu_mode=2)`, hierarchical `TP4_AR + DP2_RS` (`rows <= 48`), Cube `torch.bmm` MoE unpermute (`rows >= 64`) | `57.0 tok/s` | `965.0 tok/s` | **7/7 PASS** |
| `#268` (`triton-mhc`) | Fused Triton-Ascend 4-stream `mhc_sinkhorn_4x4` (`13.80 ms → 0.34 ms`, 40.6×) + skip dead FP32 `acc` alloc in `gmmmxfp4` | `73.3 tok/s` (+28.6%) | `1106.2 tok/s` (+14.6%) | **7/7 PASS** |
| `#269` (`triton-mhc-rope`) | Fused Triton-Ascend `mhc_pre_rmsnorm` (5–6.6×) + 1D `mhc_post` (2.6–5.9×) + bit-exact `rope_inplace_64` (2–6.6×) | `94.7 tok/s` (+66.1%) | `1293.9 tok/s` (+34.1%) | **7/7 PASS** |
| `#271` (`seq-shared-fia`, Run `0bf985c714`) | Sequence-shared FP32-accum Cube FIA for uniform DSpark verify & draft (`5×` less KV gather; `b1` step `23.10 ms` < `vllm` `24.3 ms`, `c10` step `34.52 ms` < `vllm` `35.3 ms`) | `95.7 tok/s` (TTFT `103.4 ms`) | `1360.4 tok/s` (`+41.0%` vs `02cea5c`) | **7/7 PASS** |
| `#273` (`fp8-dp-allgather`, Run `ebe433dd05`) | Bit-exact FP8-packed `DP2 AllGather` (`rows >= 64`, 48% less cross-NUMA SYS traffic; `c64` TTFT `-10.5%`, `l4k` TTFT `-10.2%`, `l32k_apc90` `113.0 tok/s` = `2.29×` vs `vllm-ascend`) | TTFT `95.9 ms` (`p99 26.3 ms`) | `1457.8 tok/s` (`+51.1%` vs `02cea5c`, p99 `161.2 ms`) | **7/7 PASS** |
| `#275` (`prefill-fia-fused-mhc`, Run `99d5db48b8`) | Prefill & mixed sequence-shared Cube FIA (`400×` less prefill KV gather) + fused 1D Triton `mhc_post_pre_rmsnorm` (`-79` launches/step) | `97.6 tok/s` (TPOT `9.91 ms`, TTFT `95.5 ms`) | `1505.5 tok/s` (`+56.0%`, p99 `84.1 ms`) | **7/7 PASS** |
| `Wave 6` (`triton-unperm-sinkrope`, Run `1666410730`) | Fused 1-pass Triton `moe_unpermute_ep` (`9.82×` at `c64`, `16.62×` at prefill, `max_diff=0.0`) + fused `mla_sink_inv_rope_64` (`4.89×` at `b1`) | `93.9 tok/s` (TTFT `89.7 ms`, p99 `23.6 ms`) | `1552.4 tok/s` (`+60.9%`, p99 `81.2 ms`) | **7/7 PASS** |
| `Wave 7` (`router-mxfp8`, Run `bc5627ed43`) | Fused Triton `dsv41_router_topk` + native A5 MXFP8 `wq_kv` / `wq_b` / `indexer.wq_b` / `dspark_lm_head` (frees `+3.20 GiB` HBM/card → `7.01 GiB` free; `c32: 1265.6 tok/s`, `c64: 1623.5 tok/s`) | `105.1 tok/s` (TPOT `9.20 ms`, TTFT `89.0 ms`) | **`1623.5 tok/s` (`+68.2%` vs `02cea5c`, p99 `79.5 ms`)** | **7/7 PASS** |
| `Wave 8` (`qkv-norm-rope-scatter`, Run `f2dbe289b1`) | Fused Triton `qkv_norm_rope_scatter` (`-132` launches/step across 44L) + DSpark fused `sink+inv_rope` (`b1` sweeps `vllm-ascend` 4-for-4: `+12.0%` Output TPS, `1.56×` TTFT) | **`122.1 tok/s` (+12.0% vs `vllm`, TPOT `7.87 ms`, TTFT `88.6 ms`, p99 `22.5 ms`)** | `1597.4 tok/s` (TTFT `1092.5 ms`, p99 `80.1 ms`) | **7/7 PASS** |
| `#276` (`Wave 9`: `dspark-shared-fix-fp8ag`, Run `76b1695d51`) | Fix dropped 3/4 TP shards of DSpark `shared_experts` on `DP=2×TP=4` (`_aux_stream` overlap + `run_shared=False` unlocking `9.82×` Triton unpermute on all 8 ranks) + DSpark FP8-packed `DP2 AllGather` (`spec_alpha: 0.3769`, `c32: 1276.1 tok/s`, `c64` step `63.97 ms`, `l32k_apc90: 128.4 tok/s` = `2.60×` vs `vllm` & `5.67×` TTFT) | `98.9 tok/s` (TTFT `89.4 ms`, step `19.64 ms`) | `1610.4 tok/s` (wall `10.17s`, TPOT `31.25 ms`, p99 `79.2 ms`) | **7/7 PASS** |
| **Latest (`Wave 10`: `triton-indexer`, Run `4ce37d01c1`)** | **Fused 1D Triton `indexer_relu_wsum_bf16` (`2.78–2.85×` faster, bit-exact, `-1.07 GiB` FP32 peak HBM; `needle_32k_cold: 10.07s → 9.67s` first sub-10s, `c10` TPOT `13.36 ms`, `c64` TTFT `1091.8 ms` & p99 ITL `78.6 ms` = `4.68×` lower than `vllm`)** | `102.2 tok/s` (TTFT `88.6 ms`, p99 `22.8 ms`) | **`1577.5 tok/s` (TTFT `1091.8 ms`, p99 `78.6 ms` = `4.68×` lower than `vllm`)** | **7/7 PASS** |

---

## 5. Micro-Profile Breakdown & Roadmap to Beat `vllm-ascend` on All Tiers

From `ZSTEP_ASCEND_OBSERVE_PATH` (`zstep triton-mhc`) and NPUGraph component profiling on 8×950PR:
- `zstep` `verify:t256:b1` = **`31.81 ms`** (`spec_alpha = 0.3649`, `2.46` tok/step) vs `vllm-ascend` `b1` `p99 ITL` ≈ **`24.3 ms`** (`~2.80` tok/step) → **`7.5 ms` step-time gap** at `b1`.
- `zstep` `verify:t512:b32` (`c64`) = **`92.14 ms`** vs `vllm-ascend` `c64` ≈ **`~55–65 ms`** → **`~30 ms` step-time gap** at `c64`.

The remaining gap comes from four concrete engineering items (all solvable natively in `zstep` without vLLM dependencies):
1. **Native AscendC / Triton-Ascend Sparse MLA & Lightning Indexer + FP8/INT8 KV Cache** (`~10–15 ms` at `c64`, **2× faster cold prefill**): `vllm-ascend:v0.30.0-a5-at625x2` uses pre-compiled A5 DSL kernels (`mixed_quant_sparse_flash_mla`, `quant_lightning_indexer_dsl`) with quantized KV, whereas `zstep` currently runs BF16 eager sparse attention (`eager_bf16`). Compiling `zstep`'s AscendC extension (`worker/csrc/ascend_ops/`) for `dav_3510` (or fusing sparse MLA + indexer in Triton-Ascend) will close the prefill and attention gap.
2. **Native W8A8-MXFP8 Dense Linears (`npu_quant_matmul` with `float8_e8m0fnu`) for `M >= 160` & Prefill** (`~1.55×` faster dense GEMMs at `M=320`, frees `~6–8 GiB` HBM/card, enabling larger `HCCL_BUFFSIZE` and `--max-prefill-chunk 2048`): micro-benchmarked at `cos_sim = 0.99915` on 950PR.
3. **Cross-NUMA Collective Optimization (`DP=2 AllGather` + `EP=8 AllReduce` = `23.8 ms` at `c64`)**: investigate CANN 9.2.1 `HCCL_OP_EXPANSION_MODE=CCU_SCHED` compatibility with `zstep`'s NPUGraph capture (currently triggers `EL0003` during graph capture) and overlap MoE communication with dense/shared-expert compute.
4. **Fused Triton-Ascend `mhc_pre_rmsnorm` + `mhc_post`** (once concurrent misaligned-batch edge case is isolated): `mhc_pre_rmsnorm` (`4.49 ms`) + `mhc_post` (`4.33 ms`) currently take `8.82 ms` at `rows=160` (`c64`), reducible to `~1.5 ms`.
