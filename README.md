# EDA First Exam (EFE) Problem Submission — `timing-global-routing-01`

> **Stage**: Physical Design — Global Routing (`Routing`)  
> **Difficulty**: Hard (`L3` — EDA Tool Source Modification, Compilation & Multi-Objective Optimization)  
> **Version**: `3.0.0`  
> **Citation**: Adapted from the **ISPD 2025 Contest on Timing- and Power-Driven Global Routing** (evaluated with official `OpenROAD_ISPD25` commit `1a29dadda2c06e2cb2f5b09b8f7425778dd88b47` and official `evaluator.cpp`).

## Repository Structure

```text
timing-global-routing-01/
├── task.toml                       # Harbor task metadata, hardware requirements & scoring contract
├── instruction.md                  # Agent-facing problem specification
├── .dockerignore                   # Excludes offline tests/, solution/, codex_harness/ from build context
├── environment/
│   ├── Dockerfile                  # Portable CUDA 11.8 + OpenROAD_ISPD25 (commit 1a29dadda) environment
│   ├── build_clean_local_image.sh  # Local clean-image builder (scrubs leakage & flattens layers)
│   └── README.md
├── workspace/                      # White-box agent workspace (mounted read-only for data/eval/refs)
│   ├── instruction.md
│   ├── README.md
│   ├── evaluation/                 # Official evaluator.cpp, openroad_evaluation.tcl, per-case eval scripts, score_all.py, anchors.json
│   ├── reference_routers/          # Non-timing-driven bases: instantgr, openroad_ispd25 (core source), fastroute, cugr
│   └── data/
│       ├── NanGate45/              # NanGate45 Open Cell Library + FakeRAM45 PDK (~7.7 MB)
│       └── benchmarks/README.md    # Placement instructions for the 6 ISPD 2025 benchmarks (~2.4 GB, not tracked in Git)
├── tests/                          # Offline Harbor grading suite
│   ├── test.sh                     # Rebuilds & grades all 6 benchmarks, writes /logs/verifier/reward.txt
│   ├── score.py                    # Unified 6-case scorer
│   └── anchors.json                # Calibrated 0-pt (InstantGR) & 100-pt (Paper-Router) anchors
├── solution/                       # Offline reference solution & calibration report (never exposed to agents)
│   ├── ref_router.tar.gz           # Stripped reference timing-driven GPU router binary
│   ├── solve.sh                    # Runs reference solution end-to-end
│   ├── calibration_report.md       # Full 6-case calibration (InstantGR, PKU human team, Paper-Router, 5h gpt-6.2-sol pilot)
│   └── reference_notes.md
└── codex_harness/                  # Reproducible 5-hour Codex CLI evaluation harness with layered :ro mounts
    ├── run_codex_5h.sh
    ├── config.toml.template
    └── README.md
```

## Benchmark Data Setup

The 6 ISPD 2025 benchmark directories (`visible_ariane`, `visible_mempool_tile_wrap`, `visible_bsg_chip`, `blind_ariane`, `blind_mempool_tile_wrap`, `blind_bsg_chip`) total **~2.4 GB** (with individual `.def`/`.net` files up to 547 MiB) and are therefore excluded from Git. See [timing-global-routing-01/workspace/data/benchmarks/README.md](timing-global-routing-01/workspace/data/benchmarks/README.md) for the exact directory layout and expected filenames.

## Scoring & Calibration Summary

- **Hard Legality Gate**: Router crash/timeout, `evaluator` exit code $\neq 1$, `open_nets != 0`, `incompleted_nets != 0`, or OpenROAD STA failure $\implies 0.0$ for that case.
- **Per-Case Formula** (equal-weight mean across all 6 benchmarks):
  $$\text{timing\_behind\_score} = \text{clip}\!\left(\frac{\text{TNS}_{\text{model}} - \text{TNS}_{\text{instantGR}}}{\text{TNS}_{\text{ref}} - \text{TNS}_{\text{instantGR}}} \times 100,\ 0,\ 100\right)$$
  $$\text{excess\_pct} = \max\!\left(0,\ \frac{\text{OF}_{\text{model}} - \text{OF}_{\text{ref}}}{\text{OF}_{\text{ref}}} \times 100\right)$$
  $$\text{score}_{\text{case}} = \text{clip}\!\left(1.0 \cdot \text{timing\_behind\_score} - 1.5 \cdot \text{excess\_pct},\ 0,\ 100\right)$$
- **Calibrated Anchors & Pilot Runs** (full table in [calibration_report.md](timing-global-routing-01/solution/calibration_report.md)):
  - **Unmodified `InstantGR` baseline**: `0.00 / 100` (`6/6` valid)
  - **Frontier AI Pilot (`gpt-6.2-sol`, 5h Codex CLI, `reasoning=high`)**: **`8.23 / 100`** (`6/6` valid; `~20 pts` on `visible_ariane` & `visible_mempool_tile_wrap`, 5.4×–7.4× `bsg_chip` overflow reduction)
  - **Real Human ISPD 2025 Contest Team (PKU)**: `26.9 / 100` (`blind` avg) / `36.6 / 100` (`visible` avg)
  - **Reference Timing-Driven Router (`solution/ref_router.tar.gz`)**: `100.00 / 100` (`6/6` valid)
