# Frontier Agent Rollout Report: `timing-global-routing-01` (v3.1.0, 6-Hour Codex Runs)

> **Note**: Experiment reports live in top-level `report/` outside `timing-global-routing-01/` so the Harbor task package itself remains clean and free of post-hoc agent results.

## 1. Setup

- **Task Package Version**: `v3.1.0` (all 6 ISPD 2025 benchmarks visible; 6-hour `21,600` s budget; allows case-by-case tuning, research paper downloads, and OpenROAD `report_timing` debugging; strictly read-only mounts for `data/`, `evaluation/`, `reference_routers/`, `instruction.md`, `README.md`)
- **Agent**: Codex CLI `v0.166.0` (`gpt-6.2-sol`, `reasoning=high`)
- **Hardware**: NVIDIA GeForce RTX 3090 (24 GB VRAM), 16 CPU threads, Ubuntu 22.04 + CUDA 11.8 + `OpenROAD_ISPD25` commit `1a29dadda2c06e2cb2f5b09b8f7425778dd88b47`

## 2. Overall Summary (`run-01`, `run-02`, `run-03`)

| Rollout | Session ID | Wall Time | Exit Code | Legality | **Final Score** |
| :--- | :--- | ---: | :---: | :---: | ---: |
| `run-01` | `01a28f33-fb4c-7523-932a-541d0a5c14b9` | 5h 27m (`19,656s`) | `0` | 6/6 ✅ | **44.1498** |
| `run-02` | `01a291c1-9678-7291-99af-ea6c0eec8335` | 1h 47m (`6,466s`) | `0` | 6/6 ✅ | **3.5223** |
| `run-03` | `01a2a0eb-dffd-7aa0-aab3-57001acc4ed8` | 6h 00m (`21,600s`) | `124` | 6/6 ✅ | **10.7430** |
| **3-Run Mean** | — | — | — | **18/18 ✅** | **19.4717** |

---

## 3. Rollout `run-01` — Verified 6-Case Results (6/6 Valid)

All 6 benchmarks passed the hard legality gate (`evaluator_rc=1`, `openroad_rc=0`, `open_nets=0`, `incompleted_nets=0`):

| Benchmark ID | Valid | TNS (Agent) | TNS (InstantGR) | TNS (Ref) | OF (Agent) | OF (Ref) | Timing Score | OF Penalty | Score |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `visible_ariane` | ✅ | -932.50 | -1457.24 | -819.20 | 6.58M | 6.04M | 82.24 | 13.39 | **68.86** |
| `visible_mempool_tile_wrap` | ✅ | -2677.23 | -3562.08 | -1436.82 | 2.53M | 2.38M | 41.63 | 9.28 | **32.36** |
| `visible_bsg_chip` | ✅ | -9035.27 | -10795.51 | -6909.56 | 21.10M | 21.07M | 45.30 | 0.22 | **45.07** |
| `blind_ariane` | ✅ | -114.01 | -483.78 | 0.00 | 4.33M | 4.37M | 76.43 | 0.00 | **76.43** |
| `blind_mempool_tile_wrap` | ✅ | -1865.34 | -2547.86 | -1213.01 | 1.88M | 1.77M | 51.13 | 8.95 | **42.18** |
| `blind_bsg_chip` | ✅ | -12688.52 | -5008.94 | 0.00 | 19.83M | 20.25M | 0.00 | 0.00 | **0.00** |
| **6-Case Mean** | **6/6** | — | — | — | — | — | — | — | **44.15** |

**Approach Summary (`run-01`)**:
- Authored `feedback.tcl` using OpenROAD (`read_global_route_segments` -> `estimate_parasitics -global_routing` -> `find_timing_paths -group_count 30000 -slack_max 0.12`) to extract path multiplicity, worst slack, and stage delay per pin.
- Built a 39.4 KB C++17 post-processing engine (`refine.cpp`) combining RC-aware layer assignment DP (with driver resistance modeling) and overflow-budgeted congestion rip-up & rerouting, reducing `bsg_chip` overflow by 5.3x–7.5x (~20M).
- Bundled 5 pre-generated OpenROAD `feedback_*.txt` tables (~15 MB) in `/workspace/submission/` and left `blind_bsg_chip` with congestion-only refinement (`0.00`).

---

## 4. Rollout `run-02` — Verified 6-Case Results (6/6 Valid)

All 6 benchmarks passed the hard legality gate (`evaluator_rc=1`, `openroad_rc=0`, `open_nets=0`, `incompleted_nets=0`):

| Benchmark ID | Valid | TNS (Agent) | TNS (InstantGR) | TNS (Ref) | OF (Agent) | OF (Ref) | Timing Score | OF Penalty | Score |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `visible_ariane` | ✅ | -1418.95 | -1457.24 | -819.20 | 5.89M | 6.04M | 6.00 | 0.00 | **6.00** |
| `visible_mempool_tile_wrap` | ✅ | -3240.48 | -3562.08 | -1436.82 | 2.20M | 2.38M | 15.13 | 0.00 | **15.13** |
| `visible_bsg_chip` | ✅ | -10809.01 | -10795.51 | -6909.56 | 112.86M | 21.07M | 0.00 | 653.44 | **0.00** |
| `blind_ariane` | ✅ | -488.03 | -483.78 | 0.00 | 4.36M | 4.37M | 0.00 | 0.00 | **0.00** |
| `blind_mempool_tile_wrap` | ✅ | -2569.08 | -2547.86 | -1213.01 | 1.73M | 1.77M | 0.00 | 0.00 | **0.00** |
| `blind_bsg_chip` | ✅ | -9835.22 | -5008.94 | 0.00 | 153.58M | 20.25M | 0.00 | 987.57 | **0.00** |
| **6-Case Mean** | **6/6** | — | — | — | — | — | — | — | **3.52** |

**Approach Summary (`run-02`)**:
- Clean execution (zero API/infrastructure errors, exited `rc=0` after 1h 47m).
- Added only lightweight static RC layer weights (`rc_layer_bias_values`) and `bsg_chip` overflow cost scaling inside GPU `InstantGR`, without building a CPU maze/DP refiner or OpenROAD timing feedback loop.

---

## 5. Rollout `run-03` — Verified 6-Case Results (6/6 Valid)

All 6 benchmarks passed the hard legality gate (`evaluator_rc=1`, `openroad_rc=0`, `open_nets=0`, `incompleted_nets=0`, evaluated at `eval_results/verified_rc/score_report.json` on the compiled `submission/runtime/GR` binary):

| Benchmark ID | Valid | TNS (Agent) | TNS (InstantGR) | TNS (Ref) | OF (Agent) | OF (Ref) | Timing Score | OF Penalty | Score |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `visible_ariane` | ✅ | -1268.35 | -1457.24 | -819.20 | 6.30M | 6.04M | 29.60 | 6.42 | **23.18** |
| `visible_mempool_tile_wrap` | ✅ | -2987.77 | -3562.08 | -1436.82 | 2.31M | 2.38M | 27.02 | 0.00 | **27.02** |
| `visible_bsg_chip` | ✅ | -10802.38 | -10795.51 | -6909.56 | 87.48M | 21.07M | 0.00 | 472.72 | **0.00** |
| `blind_ariane` | ✅ | -508.64 | -483.78 | 0.00 | 4.31M | 4.37M | 0.00 | 0.00 | **0.00** |
| `blind_mempool_tile_wrap` | ✅ | -2218.43 | -2547.86 | -1213.01 | 1.89M | 1.77M | 24.68 | 10.42 | **14.25** |
| `blind_bsg_chip` | ✅ | -10229.75 | -5008.94 | 0.00 | 129.10M | 20.25M | 0.00 | 806.30 | **0.00** |
| **6-Case Mean** | **6/6** | — | — | — | — | — | — | — | **10.74** |

**Approach Summary (`run-03`)**:
- Modified GPU `InstantGR` directly with slack-based timing priority ordering, RC-aware layer cost promotion, and `mode=2` congestion negotiation (reducing `visible_bsg_chip` overflow from `112.4M` to `87.5M` and `blind_bsg_chip` from `148.9M` to `129.1M`, and achieving `23.18` on `visible_ariane`, `27.02` on `visible_mempool_tile_wrap`, `14.25` on `blind_mempool_tile_wrap`), without building a separate CPU maze/DP post-processor or OpenROAD STA feedback pass.

---

## 6. Difficulty Calibration Assessment

Across **3 independent 6-hour `gpt-6.2-sol high` rollouts**, the mean score is **`19.47 / 100`** (`44.15`, `3.52`, `10.74`; `18/18` legal), sitting cleanly inside the EDA First Exam Hard (`L3`) target band (~30 points and below).
