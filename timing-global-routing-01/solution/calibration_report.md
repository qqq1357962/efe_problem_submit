# Calibration Report: `timing-global-routing-01`

## 1. Experimental Setup

- **Container**: `efe-timing-gr:v1` (Ubuntu 22.04, CUDA 11.8.89, g++ 11.4.0, OpenROAD `1a29dadda2c06e2cb2f5b09b8f7425778dd88b47` from `liangrj2014/OpenROAD_ISPD25`)
- **Hardware**: NVIDIA GeForce RTX 3090 (24 GB VRAM), 16 OpenROAD threads
- **Routers Calibrated**:
  1. **InstantGR (0-point baseline)**: Clean GPU global router (`/workspace/reference_routers/instantgr`), non-timing-driven, adapted only for ISPD 2025 `.cap`/`.net`/`.route` I/O formats.
  2. **Paper-Router (100-point reference)**: Reference timing-driven GPU global router from `example_binary_to_pack.tar.gz` (kept strictly offline, never exposed to agents).
  3. **PKU ISPD 2025 Contest Submission (real human reference)**: Historical evaluation logs from `eval_pku_all.log` on the exact same OpenROAD commit `1a29dadda2c06e2cb2f5b09b8f7425778dd88b47` and `evaluator.cpp`.

## 2. Measured 6-Case Benchmark Results

All 12 runs (`InstantGR` × 6 and `Paper-Router` × 6) passed strict legality checks (`evaluator_rc=1`, `openroad_rc=0`, `open_nets=0`, `incompleted_nets=0`).

| Split / Case | Nets | Router | Wall (s) | VRAM (MiB) | Eval (s) | TNS (ns) | WNS (ns) | Power (W) | Overflow Cost | WL Cost | Via Cost |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `visible/ariane` | 123,900 | InstantGR | 2.7 | 1,243 | 106 | -1457.24 | -0.512 | 0.6461 | 5,845,439.8 | 9,534,113 | 3,157,544 |
| `visible/ariane` | 123,900 | Paper-Router | 11.8 | 1,444 | 110 | **-819.20** | **-0.357** | 0.6461 | 6,038,744.5 | 9,614,334 | 3,468,104 |
| `visible/mempool_tile_wrap` | 136,120 | InstantGR | 2.2 | 1,053 | 137 | -3562.08 | -0.694 | 0.1455 | 1,997,665.9 | 8,708,828 | 3,522,740 |
| `visible/mempool_tile_wrap` | 136,120 | Paper-Router | 16.8 | 1,548 | 138 | **-1436.82** | **-0.347** | 0.1455 | 2,382,923.7 | 8,763,435 | 3,905,648 |
| `visible/bsg_chip` | 736,883 | InstantGR | 12.9 | 2,089 | 672 | -10795.51 | -0.441 | 3.050 | 112,417,112.5 | 56,296,436 | 18,184,772 |
| `visible/bsg_chip` | 736,883 | Paper-Router | 50.7 | 4,702 | 655 | **-6909.56** | **-0.387** | 3.050 | 21,071,193.0 | 56,468,205 | 19,751,332 |
| `blind/ariane` | 105,924 | InstantGR | 10.8 | 1,101 | 1,159 | -483.78 | -1.485 | 0.1561 | 4,315,370.2 | 10,000,016 | 2,909,144 |
| `blind/ariane` | 105,924 | Paper-Router | 15.2 | 1,478 | 462 | **0.00** | **0.000** | 0.1561 | 4,366,453.1 | 10,086,873 | 3,205,400 |
| `blind/mempool_tile_wrap` | 135,814 | InstantGR | 2.7 | 560 | 131 | -2547.86 | -0.598 | 0.1419 | 1,731,760.3 | 8,248,176 | 3,343,192 |
| `blind/mempool_tile_wrap` | 135,814 | Paper-Router | 14.6 | 1,526 | 128 | **-1213.01** | **-0.308** | 0.1419 | 1,770,452.9 | 8,269,787 | 3,739,712 |
| `blind/bsg_chip` | 768,239 | InstantGR | 12.9 | 1,524 | 1,007 | -5008.94 | -4.724 | 0.566 | 148,920,584.5 | 55,615,317 | 17,671,320 |
| `blind/bsg_chip` | 768,239 | Paper-Router | 51.3 | 4,834 | 942 | **0.00** | **0.000** | 0.566 | 20,250,476.5 | 55,681,967 | 19,205,936 |

### Key Empirical Observations

1. **Strong Timing Signal Across All 6 Cases**:
   - Paper-Router cuts TNS by **36%–60%** on `visible` cases and **52%–100%** on `blind` cases (fully closing timing to `TNS = 0.0` on both `blind/ariane` and `blind/bsg_chip`).
2. **True Multi-Objective Tension**:
   - On `ariane` and `mempool_tile_wrap`, InstantGR has slightly lower overflow cost than Paper-Router (`-1.2%` to `-16.2%`), proving why a naive additive formula `w1*timing + w2*overflow_score` would give unmodified InstantGR free points, whereas `clip(timing_behind_score - overflow_penalty, 0, 100)` guarantees **strict 0.0** for unmodified InstantGR.
   - On `bsg_chip` (`visible` & `blind`), InstantGR's L-shape + basic detour leaves high-congestion hotspots whose exponential overflow (`exp(0.5 * overflow)`) reaches `5.3x–7.4x` of Paper-Router. Thus, scoring well on `bsg_chip` requires improving **both** timing and congestion!

## 3. Overflow Penalty Slope ($k$) Calibration

Formula:
$$\text{timing\_behind\_score} = \text{clip}\left(\frac{\text{TNS}_{\text{model}} - \text{TNS}_{\text{instantGR}}}{\text{TNS}_{\text{ref}} - \text{TNS}_{\text{instantGR}}} \times 100,\ 0,\ 100\right)$$
$$\text{excess\_pct} = \max\left(0,\ \frac{\text{OF}_{\text{model}} - \text{OF}_{\text{ref}}}{\text{OF}_{\text{ref}}} \times 100\right)$$
$$\text{score} = \text{clip}\left(1.0 \cdot \text{timing\_behind\_score} - k \cdot \text{excess\_pct},\ 0,\ 100\right)$$

Because `evaluator.cpp` computes `overflow_cost` via an **exponential** loss $\sum \exp(0.5 \cdot \text{overflow})$, even a small congestion difference causes a 10%–26% increase in `overflow_cost`. Testing against a real top-ranking human ISPD 2025 contest team (**PKU**):

| Slope $k$ | InstantGR (Blind Avg) | PKU `blind/ariane` | PKU `blind/tile` (TBS=84.4, +26.0% OF) | PKU `blind/bsg` (TBS=54.6, +12.8% OF) | **PKU Blind Avg** | Paper-Router (Blind Avg) | Overflow Excess to Zero a 100-pt Timing Score |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `10.0` (initial draft) | 0.0 | 0.0 | 0.0 | 0.0 | **0.0** | 100.0 | +10.0% |
| `5.0` | 0.0 | 0.0 | 0.0 | 0.0 | **0.0** | 100.0 | +20.0% |
| `3.0` | 0.0 | 0.0 | 6.4 | 16.3 | **7.6** | 100.0 | +33.3% |
| `2.0` | 0.0 | 0.0 | 32.4 | 29.1 | **20.5** | 100.0 | +50.0% |
| **`1.5` (Calibrated v1)** | **0.0** | **0.0** | **45.4** | **35.4** | **26.9** | **100.0** | **+66.7%** |
| `1.0` | 0.0 | 0.0 | 58.4 | 41.8 | **33.4** | 100.0 | +100.0% |

### Recommendation Adopted for v1: **`k = 1.5`**
- Under `k = 10` or `k = 5`, even a strong human ISPD 2025 contest solution scores `0.0 / 100` on every blind case, producing a dead floor with zero model differentiation.
- Under **`k = 1.5`**:
  - Unmodified `InstantGR` scores strictly **`0.0`**.
  - Expert `Paper-Router` scores strictly **`100.0`**.
  - A strong human ISPD 2025 contest team (PKU) scores **`26.9 / 100`** on `blind` (`36.6 / 100` on `visible`), cleanly matching the EDA First Exam difficulty calibration target (~30 points for strong solutions).
  - Any reckless timing-only hack that blows up exponential overflow by $\ge 66.7\%$ is still zeroed out to **`0.0`**.
- `k` is stored in a single parameter `scoring.overflow_penalty_k` in `tests/anchors.json` so v2 calibration adjustments require changing only one number.

## 4. Frontier Agent Pilot Verification (`gpt-6.2-sol`, 5-Hour Budget)

To verify end-to-end solvability, legality gating, white-box tooling, and difficulty headroom, we ran a 5-hour autonomous Codex CLI (`gpt-6.2-sol`, `reasoning=high`, NVIDIA RTX 3090, strictly read-only mounts for `data/`, `evaluation/`, `reference_routers/`, `instruction.md`) against v3.0.0 (`all 6 cases visible`).

- **Approach developed autonomously by the agent**:
  - Extended GPU `InstantGR` (`GR`) to parse `.net` pin slack and `--tech/setRC.tcl` (NanGate45 metal-layer R/C) into slack-weighted RC costs for GPU pattern routing and detour passes.
  - Authored a standalone C++17 CPU post-processing engine (`refine.cpp`, 38.8 KB) performing congestion rip-up, bounded 3D maze rerouting, tree layer assignment, and alternate rectilinear pattern selection with joint wire + via demand accounting.
  - Zero per-case hardcoding; single general binary & parameter set across all 6 benchmarks.
- **Verified 6-Case Results (`6/6` valid, `open_nets=0`, `incompleted_nets=0`)**:

| Benchmark | Valid | TNS (Agent) | TNS (IGR) | TNS (Ref) | OF (Agent) | OF (Ref) | Timing Score | OF Penalty | **Score** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `visible_ariane` | ✅ | -1319.51 | -1457.24 | -819.20 | 6.11M | 6.04M | 21.59 | 1.78 | **19.81** |
| `visible_mempool_tile_wrap` | ✅ | -3130.82 | -3562.08 | -1436.82 | 2.09M | 2.38M | 20.29 | 0.00 | **20.29** |
| `visible_bsg_chip` | ✅ | -10513.81 | -10795.51 | -6909.56 | 20.68M | 21.07M | 7.25 | 0.00 | **7.25** |
| `blind_ariane` | ✅ | -527.84 | -483.78 | 0.00 | 4.28M | 4.37M | 0.00 | 0.00 | **0.00** |
| `blind_mempool_tile_wrap` | ✅ | -2521.04 | -2547.86 | -1213.01 | 1.72M | 1.77M | 2.01 | 0.00 | **2.01** |
| `blind_bsg_chip` | ✅ | -8168.47 | -5008.94 | 0.00 | 20.19M | 20.25M | 0.00 | 0.00 | **0.00** |
| **6-Case Mean** | **6/6** | — | — | — | — | — | — | — | **8.23** |

- **Takeaways for Benchmark Quality**:
  - **Solvable yet genuinely Hard (L3)**: A frontier coding agent produces a clean, legal, two-stage GPU+CPU timing-driven router that reduces `bsg_chip` overflow by **5.4×–7.4×** (beating reference overflow on 5/6 cases) and reaches **~20 pts** on `visible_ariane` and `visible_mempool_tile_wrap`, achieving **`8.2268 / 100`** overall.
  - **Clear algorithmic ceiling**: Static placement-slack weighting alone struggles on `blind_ariane` (only 1.28% pre-route negative-slack pins) and `blind_bsg_chip` (only 0.057% pre-route negative-slack pins), where protecting near-critical positive-slack nets and/or integrating incremental STA/Elmore delay modeling is required to close timing toward the 100-point reference (`TNS = 0.0`).
