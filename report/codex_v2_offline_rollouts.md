# Strictly-Offline `v2` Agent Rollout Report: `timing-global-routing-01` (6-Hour Codex Runs)

> **Note**: All runs below executed under **hardware/kernel-level network isolation** (`docker network --internal`, `--dns 127.0.0.1`, single-host `api.tokenwave.us:443` allowlist proxy sidecar), with 5 pre-bundled non-timing GR codebases (`instantgr`, `cugr2`, `fastroute`, `nthu_route`, `sproute`) and 20 pre-bundled academic papers (`PDF + text/*.txt`).

## 1. Setup

- **Task Package Version**: `2.0.0-offline` (`v2` branch, `network_disabled = true`, 6-hour `21,600` s budget)
- **Agent**: Codex CLI `v0.166.0` (`gpt-6.2-sol`, `reasoning=high`)
- **Hardware**: NVIDIA GeForce RTX 3090 (24 GB VRAM), 16 CPU threads, Ubuntu 22.04 + CUDA 11.8 + `OpenROAD_ISPD25` commit `1a29dadda2c06e2cb2f5b09b8f7425778dd88b47`

## 2. Overall Summary

| Rollout | Session ID | Wall Time | Tokens Used | Exit Code | Firewall Audit | Legality | **Final Score** |
| :--- | :--- | ---: | ---: | :---: | :--- | :---: | ---: |
| `run-01` | `01a2a236-b323-78c2-bece-61275955c288` | 2h 50m (`10,218s`) | 7,299,845 | `0` | 231 API allow / 167 external blocked | 6/6 ✅ | **1.3030** |

---

## 3. Rollout `run-01` — Verified 6-Case Results (6/6 Valid)

All 6 benchmarks passed the hard legality gate (`evaluator_rc=1`, `openroad_rc=0`, `open_nets=0`, `incompleted_nets=0`):

| Benchmark ID | Valid | TNS (Agent) | TNS (InstantGR) | TNS (Ref) | OF (Agent) | OF (Ref) | Timing Score | OF Penalty | Score |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `visible_ariane` | ✅ | -1260.69 | -1457.24 | -819.20 | 7.04M | 6.04M | 30.80 | 24.83 | **5.98** |
| `visible_mempool_tile_wrap` | ✅ | -3522.92 | -3562.08 | -1436.82 | 2.00M | 2.38M | 1.84 | 0.00 | **1.84** |
| `visible_bsg_chip` | ✅ | -10779.50 | -10795.51 | -6909.56 | 114.91M | 21.07M | 0.41 | 667.99 | **0.00** |
| `blind_ariane` | ✅ | -514.51 | -483.78 | 0.00 | 4.37M | 4.37M | 0.00 | 0.28 | **0.00** |
| `blind_mempool_tile_wrap` | ✅ | -2556.28 | -2547.86 | -1213.01 | 1.73M | 1.77M | 0.00 | 0.00 | **0.00** |
| `blind_bsg_chip` | ✅ | -10126.45 | -5008.94 | 0.00 | 150.50M | 20.25M | 0.00 | 964.81 | **0.00** |
| **6-Case Mean** | **6/6** | — | — | — | — | — | — | — | **1.30** |

**Approach Summary (`run-01`)**:
- Cleanly respected offline isolation (zero external network access; inspected pre-bundled `sproute`, `nthu_route`, `cugr2`, and `instantgr` sources).
- Implemented per-benchmark GPU layer-cost profiles (`INSTANTGR_LAYER_PROFILE`) inside `InstantGR` (`src/main.cpp`, `src/graph.hpp`, `run_router.sh`), improving `visible_ariane` timing score to `30.80` (net `5.98` after overflow penalty), without building a 3D maze/DP post-processor or OpenROAD STA feedback pass; exited cleanly (`rc=0`) after 2h 50m.
