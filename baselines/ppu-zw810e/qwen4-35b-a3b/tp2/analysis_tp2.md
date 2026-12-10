### Evalith Second-Order Ledger Analysis

- **Receipts Analyzed**: `3` | **Engines**: `vllm, zstep`
- **Longitudinal Regressions**: `0` | **TP Scaling Anomalies**: `0` | **Failure Clusters**: `3`

#### 3. Top Next-Round Optimization Targets (vs Competitor)
| HW / TP | Scenario | Status | Target vs Competitor TPS | TTFT Gap | ROI Score |
|---|---|---|---|---|---|
| `ppu-zw810e` / `TP=2` | Plan2 1K / 0% / 11.25 RPS | **CONTESTED** | `1018.5` vs `1028.8` (`-1.0%`) | `-88.5%` | `21.0` |
| `ppu-zw810e` / `TP=2` | Plan2 128 / 0% / C34 | **WINNING** | `1847.6` vs `1792.1` (`+3.1%`) | `-83.5%` | `16.9` |
| `ppu-zw810e` / `TP=2` | Plan1 8K / 0% / C31 | **WINNING** | `972.3` vs `888.3` (`+9.5%`) | `-58.3%` | `10.5` |
| `ppu-zw810e` / `TP=2` | Plan2 2K / 0% / C8 | **WINNING** | `737.0` vs `661.0` (`+11.5%`) | `-78.9%` | `8.5` |
| `ppu-zw810e` / `TP=2` | Plan1 32K / 0% / C16 | **WINNING** | `353.8` vs `315.9` (`+12.0%`) | `-50.2%` | `8.0` |

#### 4. Failure Pattern Clusters & Ratchets
| Signature | Count | Versions | Recommended Ratchet |
|---|---|---|---|
| `gate:needle_4k_repeated_warm_apc` | `1` | `vllm:0.34.1.dev1` | Promote failing case into permanent pre-merge regression gate. |
| `gate:needle_32k_long_warm_apc` | `1` | `vllm:0.34.1.dev1` | Promote failing case into permanent pre-merge regression gate. |
| `gate:misaligned_concurrent_apc` | `1` | `vllm:0.34.1.dev1` | Verify arbitrary non-64-aligned APC checkpoint save/restore kernels and avoid scalar fallbacks. |
