# EDA First Exam (EFE) Problem Submission — `timing-global-routing-01`

> **Stage**: Physical Design — Global Routing (`Routing`)  
> **Difficulty**: Hard (`L3` — EDA Tool Source Modification, Compilation & Multi-Objective Optimization)  
> **Version**: `3.1.0`  
> **Time Budget**: `6 hours` (`21,600` seconds)  
> **Citation**: Adapted from the **ISPD 2025 Contest on Timing- and Power-Driven Global Routing** (evaluated with official `OpenROAD_ISPD25` commit `1a29dadda2c06e2cb2f5b09b8f7425778dd88b47` and official `evaluator.cpp`).

## Repository Structure

```text
.
├── README.md                       # Overview of submission package and pilot results
├── .gitignore                      # Excludes 2.4 GB raw ISPD 2025 benchmark files and transient outputs
├── report/                         # Experimental & pilot evaluation reports (kept outside the task package)
│   ├── codex_v3_5h_pilot.md        # 5-hour Codex (gpt-6.2-sol) v3.0.0 pilot evaluation report (8.23)
│   └── codex_v4_6h_rollouts.md     # 6-hour Codex (gpt-6.2-sol) v3.1.0 rollouts report (run-01: 44.15, run-02: 3.52, mean: 23.84)
└── timing-global-routing-01/       # Self-contained Harbor task deliverable
    ├── task.toml                   # Harbor task metadata, hardware requirements & scoring contract
    ├── instruction.md              # Agent-facing problem specification, hints & rules
    ├── .dockerignore               # Excludes offline tests/, solution/, codex_harness/ from build context
    ├── environment/
    │   ├── Dockerfile              # Portable CUDA 11.8 + OpenROAD_ISPD25 (commit 1a29dadda) environment
    │   ├── build_clean_local_image.sh
    │   └── README.md
    ├── workspace/                  # Agent workspace (mounted read-only for data/eval/refs)
    │   ├── instruction.md
    │   ├── README.md
    │   ├── evaluation/             # Official evaluator.cpp, openroad_evaluation.tcl, per-case eval scripts, score_all.py, anchors.json
    │   ├── reference_routers/      # Useful reference code: instantgr, openroad_ispd25, fastroute, cugr
    │   └── data/
    │       ├── NanGate45/          # NanGate45 Open Cell Library + FakeRAM45 PDK (~7.7 MB)
    │       └── benchmarks/README.md # Placement instructions for the 6 ISPD 2025 benchmarks (~2.4 GB)
    ├── tests/                      # Offline Harbor grading suite
    │   ├── test.sh                 # Rebuilds & grades all 6 benchmarks, writes /logs/verifier/reward.txt
    │   ├── score.py                # Unified 6-case scorer
    │   └── anchors.json            # Calibrated 0-pt (InstantGR) & 100-pt (Paper-Router) anchors
    ├── solution/                   # Offline reference solution & anchor calibration (never exposed to agents)
    │   ├── ref_router.tar.gz       # Stripped reference timing-driven GPU router binary
    │   ├── solve.sh                # Runs reference solution end-to-end
    │   ├── calibration_report.md   # Offline 6-case anchor & penalty-slope (k=1.5) calibration
    │   └── reference_notes.md
    └── codex_harness/              # Reproducible 6-hour Codex CLI evaluation harness with layered :ro mounts
        ├── run_codex_6h.sh
        ├── config.toml.template
        └── README.md
```

## Benchmark Data Setup

The 6 ISPD 2025 benchmark directories (`visible_ariane`, `visible_mempool_tile_wrap`, `visible_bsg_chip`, `blind_ariane`, `blind_mempool_tile_wrap`, `blind_bsg_chip`) total **~2.4 GB** (with individual `.def`/`.net` files up to 547 MiB) and are therefore excluded from Git. See [timing-global-routing-01/workspace/data/benchmarks/README.md](timing-global-routing-01/workspace/data/benchmarks/README.md) for the exact directory layout and expected filenames.

## Scoring & Calibration Summary

- **Hard Legality Gate**: Router crash/timeout, `evaluator` exit code != 1, `open_nets != 0`, `incompleted_nets != 0`, or OpenROAD STA failure yields strictly `0.0` for that case.
- **Per-Case & Final Score Formula** (equal-weight mean across all 6 benchmarks):

```math
\begin{aligned}
\text{timing\_behind\_score} &= \text{clip}\left(\frac{\text{TNS}_{\text{model}} - \text{TNS}_{\text{instantGR}}}{\text{TNS}_{\text{ref}} - \text{TNS}_{\text{instantGR}}} \times 100,\ 0,\ 100\right) \\[6pt]
\text{excess\_pct} &= \max\left(0,\ \frac{\text{OF}_{\text{model}} - \text{OF}_{\text{ref}}}{\text{OF}_{\text{ref}}} \times 100\right) \\[6pt]
\text{score}_{\text{case}} &= \text{clip}\left(1.0 \cdot \text{timing\_behind\_score} - 1.5 \cdot \text{excess\_pct},\ 0,\ 100\right) \\[6pt]
\text{Final Score} &= \frac{1}{6}\sum_{c \in \text{6 benchmarks}} \text{score}_{c}
\end{aligned}
```

- **Anchor Calibration** (see [calibration_report.md](timing-global-routing-01/solution/calibration_report.md)):
  - **Unmodified `InstantGR` baseline**: `0.00 / 100` (`6/6` valid)
  - **Real Human ISPD 2025 Contest Team (PKU)**: `26.9 / 100` (`blind_*` avg) / `36.6 / 100` (`visible_*` avg)
  - **Reference Timing-Driven Router (`solution/ref_router.tar.gz`)**: `100.00 / 100` (`6/6` valid)
- **Agent Pilot Reports** (see [report/](report/)):
  - **v3.0.0 5-hour Codex (`gpt-6.2-sol`) pilot**: **`8.23 / 100`** (`6/6` valid) — details in [report/codex_v3_5h_pilot.md](report/codex_v3_5h_pilot.md).
  - **v3.1.0 6-hour Codex (`gpt-6.2-sol`) rollouts**: **`run-01 = 44.15`**, **`run-02 = 3.52`**, **2-run mean = `23.84 / 100`** (`12/12` valid) — details in [report/codex_v4_6h_rollouts.md](report/codex_v4_6h_rollouts.md).
