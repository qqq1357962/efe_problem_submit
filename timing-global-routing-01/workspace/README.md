# Workspace Guide (`timing-global-routing-01`, Offline v2)

Welcome to the **offline** Timing-Driven Global Routing workspace (all 6 ISPD 2025 benchmarks visible; external internet disabled).

## Directory Layout (Read-Only vs. Writable)

### Read-Only Reference & Evaluation Materials (`:ro`)
- `instruction.md`: Full problem specification, hints, 6-case anchor table, scoring formula, and rules.
- `data/`:
  - `NanGate45/`: Standard cell & FakeRAM45 LEF/LIB files plus `setRC.tcl`.
  - `benchmarks/`: All 6 benchmark cases (`visible_ariane`, `visible_mempool_tile_wrap`, `visible_bsg_chip`, `blind_ariane`, `blind_mempool_tile_wrap`, `blind_bsg_chip`).
- `reference_routers/` (5 open-source non-timing-driven GR codebases + OpenROAD source):
  - `instantgr/`: **0-point baseline** GPU global router (adapted to ISPD 2025 `.cap`/`.net`/`.route` I/O). Copy to `/workspace/work/` or `/workspace/submission/` before editing and building.
  - `cugr2/`: CUGR 2.0 (`EDGE`) DAG-based 3D global router.
  - `fastroute/`: FastRoute 4.1 (OpenROAD `grt`).
  - `nthu_route/`: NTHU-Route (history-based congestion negotiation & layer assignment).
  - `sproute/`: SPRoute (parallel negotiation-based global router).
  - `openroad_ispd25/`: C++ source of the pinned ISPD 2025 OpenROAD release (`grt`, `sta`, `rsz`, `stt`, `odb`, `rcx`).
- `reference_papers/` (20 pre-bundled academic papers):
  - `INDEX.md`: Categorized index of all 20 papers.
  - `*.pdf`: Original paper PDFs.
  - `text/*.txt`: Extracted plain-text versions searchable with `rg`, `grep`, `sed`.
- `evaluation/`:
  - `evaluator.cpp`, `Makefile`, `openroad_evaluation.tcl`, `parse_metrics.py`, `score_all.py`, `anchors.json`.
  - Per-case scripts: `eval_visible_ariane.sh`, `eval_visible_mempool_tile_wrap.sh`, `eval_visible_bsg_chip.sh`, `eval_blind_ariane.sh`, `eval_blind_mempool_tile_wrap.sh`, `eval_blind_bsg_chip.sh`, plus `eval_all.sh`.

> **Note on OpenROAD `global_route` flags**: In `OpenROAD_ISPD25`, `global_route -capacity_file` and `-net_file` are **export/output** flags documenting how `.cap` and `.net` files are generated — NOT input flags.

### Writable Development & Deliverable Directories
- `/workspace/work/`: Working directory for copying reference sources, prototyping, and experimenting.
- `/workspace/eval_results/`: Evaluation logs, temporary `.route` files, and JSON metric summaries.
- `/workspace/submission/`: **Your Harbor deliverable directory** (`build.sh`, `run_router.sh`, source code, compiled binaries, and runtime LUTs).

## Quick Baseline Verification (Sequential GPU Runs)

```bash
# 1. Run InstantGR baseline on visible_ariane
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
