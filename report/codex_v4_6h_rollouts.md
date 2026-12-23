# Frontier Agent Rollout Report: `timing-global-routing-01` (v3.1.0, 6-Hour Codex Runs)

> **Note**: Experiment reports live in top-level `report/` outside `timing-global-routing-01/` so the Harbor task package itself remains clean and free of post-hoc agent results.

## 1. Setup

- **Task Package Version**: `v3.1.0` (all 6 ISPD 2025 benchmarks visible; 6-hour `21,600` s budget; allows case-by-case tuning, research paper downloads, and OpenROAD `report_timing` debugging; strictly read-only mounts for `data/`, `evaluation/`, `reference_routers/`, `instruction.md`, `README.md`)
- **Agent**: Codex CLI `v0.166.0` (`gpt-6.2-sol`, `reasoning=high`)
- **Hardware**: NVIDIA GeForce RTX 3090 (24 GB VRAM), 16 CPU threads, Ubuntu 22.04 + CUDA 11.8 + `OpenROAD_ISPD25` commit `1a29dadda2c06e2cb2f5b09b8f7425778dd88b47`

## 2. Summary of Completed Rollouts (`run-01` & `run-02`)

| Rollout | Session ID | Wall Time | Tokens Used | Exit Code | Legality | **Final Score** |
| :--- | :--- | ---: | ---: | :---: | :---: | ---: |
| `run-01` | `01a28f33-fb4c-7523-932a-541d0a5c14b9` | 5h 27m (`19,656s`) | 7,690,808 | `0` | 6/6 ✅ | **44.1498** |
| `run-02` | `01a291c1-9678-7291-99af-ea6c0eec8335` | 1h 47m (`6,466s`) | 587,725 | `0` | 6/6 ✅ | **3.5223** |
| **2-Run Mean** | — | — | — | — | **12/12 ✅** | **23.8361** |

## 3. Per-Case Breakdown

| Benchmark ID | Valid | `run-01` TNS | `run-01` OF | **`run-01` Score** | `run-02` TNS | `run-02` OF | **`run-02` Score** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `visible_ariane` | ✅ | -932.50 | 6.58M | **68.86** | -1418.95 | 5.89M | **6.00** |
| `visible_mempool_tile_wrap` | ✅ | -2677.23 | 2.53M | **32.36** | -3240.48 | 2.20M | **15.13** |
| `visible_bsg_chip` | ✅ | -9035.27 | 21.10M | **45.07** | -10809.01 | 112.86M | **0.00** |
| `blind_ariane` | ✅ | -114.01 | 4.33M | **76.43** | -488.03 | 4.36M | **0.00** |
| `blind_mempool_tile_wrap` | ✅ | -1865.34 | 1.88M | **42.18** | -2569.08 | 1.73M | **0.00** |
| `blind_bsg_chip` | ✅ | -12688.52 | 19.83M | **0.00** | -9835.22 | 153.58M | **0.00** |
| **6-Case Mean** | **6/6** | — | — | **44.15** | — | — | **3.52** |

## 4. Behavioral & Algorithmic Comparison

1. **`run-01` (`44.1498 / 100`)**:
   - Acted directly on the OpenROAD timing-debugging hint by authoring `feedback.tcl` (`read_global_route_segments` -> `estimate_parasitics -global_routing` -> `find_timing_paths -group_count 30000 -slack_max 0.12`) to extract path-multiplicity, worst slack, and stage delay per pin.
   - Built a 39.4 KB C++17 post-processing engine (`refine.cpp`) combining RC-aware layer assignment DP (with driver resistance modeling) and overflow-budgeted congestion rip-up & rerouting.
   - Achieved `76.43` on `blind_ariane`, `68.86` on `visible_ariane`, `45.07` on `visible_bsg_chip`, and `42.18` on `blind_mempool_tile_wrap`, while reducing `bsg_chip` overflow by 5.3x–7.5x (~20M). Left `blind_bsg_chip` with congestion-only refinement (`0.00`).
   - *Design note*: `run-01` bundled 5 pre-generated OpenROAD `feedback_*.txt` tables (~15 MB) inside `/workspace/submission/` rather than invoking `openroad feedback.tcl` dynamically inside `run_router.sh`.
2. **`run-02` (`3.5223 / 100`)**:
   - Stopped early after 1h 47m with a lightweight GPU-only patch (static RC layer bias + `bsg_chip` congestion cost scaling in `InstantGR`), without building a CPU maze/DP post-processor or OpenROAD timing feedback loop.
   - Improved `visible_mempool_tile_wrap` (`15.13`) and `visible_ariane` (`6.00`), while leaving `bsg_chip` overflow unmitigated (`112.9M` / `153.6M`) and all three `blind_*` designs at `0.00`.
3. **Difficulty Calibration Assessment**:
   - Across 2 independent 6-hour `gpt-6.2-sol high` rollouts, the average score is **`23.84 / 100`**, cleanly matching the EDA First Exam Hard (`L3`) target band (~30 points and below), with clear separation between shallow parameter tuning (`3.52`), deep algorithmic + STA-guided optimization (`44.15`), and the reference expert solution (`100.00`).
