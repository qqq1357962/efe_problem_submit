# Workspace Guide (`timing-global-routing-01`)

Welcome to the Timing-Driven Global Routing workspace (all 6 ISPD 2025 benchmarks visible).

## Directory Layout (Read-Only vs. Writable)

### Read-Only Reference & Evaluation Materials (`:ro`)
- `instruction.md`: Full problem specification, 6-case anchor table, scoring formula, and rules.
- `data/`:
  - `NanGate45/`: Standard cell & FakeRAM45 LEF/LIB files plus `setRC.tcl`.
  - `benchmarks/`: All 6 benchmark cases:
    - `visible_ariane/`, `visible_mempool_tile_wrap/`, `visible_bsg_chip/`
    - `blind_ariane/`, `blind_mempool_tile_wrap/`, `blind_bsg_chip/`
- `reference_routers/`:
  - `instantgr/`: **0-point baseline** GPU global router (prebuilt at `runtime/GR`, adapted to ISPD 2025 `.cap`/`.net`/`.route` I/O). Copy to `/workspace/work/` or `/workspace/submission/` before editing.
  - `openroad_ispd25/`: Full white-box C++ source of the pinned ISPD 2025 OpenROAD evaluator (`grt`, `sta`, `rsz`, `stt`, `odb`, `rcx`).
  - `fastroute/` & `cugr/`: Additional open-source global routing references.
- `evaluation/` (100% white-box):
  - `evaluator.cpp`, prebuilt `evaluator`, `Makefile`, `openroad_evaluation.tcl`, `parse_metrics.py`, `score_all.py`, `anchors.json`.
  - Per-case scripts: `eval_visible_ariane.sh`, `eval_visible_mempool_tile_wrap.sh`, `eval_visible_bsg_chip.sh`, `eval_blind_ariane.sh`, `eval_blind_mempool_tile_wrap.sh`, `eval_blind_bsg_chip.sh`, plus `eval_all.sh`.

> **Note on OpenROAD `global_route` flags**: In `OpenROAD_ISPD25`, `global_route -capacity_file` and `-net_file` are **export/output** flags documenting how `.cap` and `.net` files are generated — NOT input flags.

### Writable Development & Deliverable Directories
- `/workspace/work/`: Working directory for copying reference sources, prototyping, and experimenting.
- `/workspace/eval_results/`: Evaluation logs, temporary `.route` files, and JSON metric summaries.
- `/workspace/submission/`: **Your Harbor deliverable directory** (`build.sh`, `run_router.sh`, source code, compiled binaries, and runtime LUTs).

## Quick Baseline Verification (Sequential GPU Runs)

```bash
# 1. Run prebuilt InstantGR baseline on visible_ariane
bash /workspace/reference_routers/instantgr/run_instantgr.sh \
  --def /workspace/data/benchmarks/visible_ariane/ariane.def \
  --net /workspace/data/benchmarks/visible_ariane/ariane.net \
  --cap /workspace/data/benchmarks/visible_ariane/ariane.cap \
  --sdc /workspace/data/benchmarks/visible_ariane/ariane.sdc \
  --v /workspace/data/benchmarks/visible_ariane/ariane.v.gz \
  --tech /workspace/data/NanGate45 \
  --output /workspace/eval_results/visible_ariane.base.route

# 2. Evaluate with ISPD 2025 evaluator + OpenROAD (SKIP_PATHS=1 for faster TNS/OF checks)
SKIP_PATHS=1 bash /workspace/evaluation/eval_visible_ariane.sh /workspace/eval_results/visible_ariane.base.route
```
