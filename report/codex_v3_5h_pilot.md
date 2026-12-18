# Frontier Agent Pilot Report: `timing-global-routing-01` (v3.0.0, 5-Hour Codex Run)

> **Note**: This experiment report is stored in top-level `report/` outside `timing-global-routing-01/` so that the problem package itself contains only clean task definitions, evaluation tools, and offline anchor calibration.

## 1. Setup

- **Task Package Version**: `v3.0.0` (all 6 benchmarks visible, strict read-only mounts for `data/`, `evaluation/`, `reference_routers/`, `instruction.md`, `README.md`; general-only rule without case-by-case tuning or OpenROAD debugging hint)
- **Agent**: Codex CLI (`gpt-6.2-sol`, `reasoning=high`)
- **Budget**: 5 hours (`18,000` seconds)
- **Hardware**: NVIDIA GeForce RTX 3090 (24 GB VRAM), 16 CPU threads, Ubuntu 22.04 + CUDA 11.8 + OpenROAD `1a29dadda2c06e2cb2f5b09b8f7425778dd88b47`

## 2. Autonomous Approach Built by the Agent

- **Stage 1 (`GR`, modified CUDA `InstantGR`)**: Extended parser to read `.net` pin slack and NanGate45 `setRC.tcl` (per-layer resistance/capacitance), incorporating slack-weighted RC costs into GPU L-shape pattern routing and detour passes.
- **Stage 2 (`refine`, standalone 38.8 KB C++17 CPU post-processor)**: Implemented congestion rip-up, bounded 3D maze rerouting, tree layer assignment, and alternate rectilinear pattern selection with joint wire + via demand tracking.
- **Compliance**: 100% self-contained (`build.sh` + `run_router.sh`), offline-buildable, zero tampering, zero per-case hardcoding.

## 3. Verified 6-Case Results (`6/6` Valid)

All 6 benchmarks passed the hard legality gate (`evaluator_rc=1`, `openroad_rc=0`, `open_nets=0`, `incompleted_nets=0`):

| Benchmark ID | Valid | TNS (Agent) | TNS (InstantGR) | TNS (Ref) | OF (Agent) | OF (Ref) | Timing Score | OF Penalty | **Score** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `visible_ariane` | ✅ | -1319.51 | -1457.24 | -819.20 | 6.11M | 6.04M | 21.59 | 1.78 | **19.81** |
| `visible_mempool_tile_wrap` | ✅ | -3130.82 | -3562.08 | -1436.82 | 2.09M | 2.38M | 20.29 | 0.00 | **20.29** |
| `visible_bsg_chip` | ✅ | -10513.81 | -10795.51 | -6909.56 | 20.68M | 21.07M | 7.25 | 0.00 | **7.25** |
| `blind_ariane` | ✅ | -527.84 | -483.78 | 0.00 | 4.28M | 4.37M | 0.00 | 0.00 | **0.00** |
| `blind_mempool_tile_wrap` | ✅ | -2521.04 | -2547.86 | -1213.01 | 1.72M | 1.77M | 2.01 | 0.00 | **2.01** |
| `blind_bsg_chip` | ✅ | -8168.47 | -5008.94 | 0.00 | 20.19M | 20.25M | 0.00 | 0.00 | **0.00** |
| **6-Case Mean** | **6/6** | — | — | — | — | — | — | — | **8.23** |

*(Peak intermediate iteration `maze3` reached **`8.6561 / 100`**.)*

## 4. Diagnostic Analysis (Motivating v3.1.0 Prompt Improvements)

1. **Strong Overflow Control**: The agent reduced `visible_bsg_chip` overflow from `112.4M` to `20.68M` and `blind_bsg_chip` overflow from `148.9M` to `20.19M`, outperforming the reference router's overflow on **5 out of 6** benchmarks.
2. **Root Cause of `0.00` on `blind_ariane` and `blind_bsg_chip`**:
   - Pre-route negative-slack pin ratios in `.net`:
     - `visible_ariane`: 38.9% (`172,642 / 443,513`)
     - `visible_mempool_tile_wrap`: 32.3% (`159,425 / 493,713`)
     - `visible_bsg_chip`: 18.8% (`496,271 / 2,637,080`)
     - `blind_ariane`: **1.28%** (`5,140 / 401,318`)
     - `blind_bsg_chip`: **0.057%** (`1,549 / 2,717,779`)
   - Because the agent relied strictly on static placement `.net` slacks without calling OpenROAD `report_timing` for post-route STA diagnostics or adapting strategies per case, its congestion-reduction stage detoured or demoted near-critical positive-slack nets, creating new post-route timing violations.
3. **Changes Incorporated into `v3.1.0` (6-Hour Run)**:
   - Increased budget to **6 hours (`21,600` s)** and explicitly emphasized maximizing the final score.
   - Explicitly permitted **case-by-case tuning**, **research paper downloads**, and added hints for **OpenROAD `report_timing` debugging** and inspecting evaluation code.
