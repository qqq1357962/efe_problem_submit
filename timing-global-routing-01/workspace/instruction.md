# Task: Timing-Driven Global Routing (`timing-global-routing-01`, Offline v2)

> **Stage**: Physical Design — Global Routing (`Routing`)  
> **Difficulty**: Hard (`L3` — EDA Tool Source Modification, Compilation & Multi-Objective Optimization)  
> **Time Budget**: **6 hours (`21,600` seconds)**  
> **Network Mode**: **Offline** (no external internet access inside the evaluation sandbox; all reference codebases, papers, PDK, and benchmarks are pre-bundled locally)  
> **Hardware**: NVIDIA GPU (CUDA 11.8) + Multi-core CPU available inside the container.

---

## 1. Background & Citation

This benchmark task is adapted from the **ISPD 2025 Contest on Timing- and Power-Driven Global Routing** (International Symposium on Physical Design, 2025), using the open-source **NanGate45** technology library (`NangateOpenCellLibrary` + `FakeRAM45`) and the official ISPD 2025 OpenROAD static timing evaluator:

- **Official Evaluator OpenROAD Repository**: `https://github.com/liangrj2014/OpenROAD_ISPD25.git`
- **Pinned Commit Hash**: **`1a29dadda2c06e2cb2f5b09b8f7425778dd88b47`** (pre-installed at `/usr/local/bin/openroad`; verify via `openroad -version`).
- **Pre-Bundled Non-Timing-Driven Global Routing Reference Codebases (5 Codebases in `/workspace/reference_routers/`)**:
  1. **InstantGR** (`/workspace/reference_routers/instantgr`): GPU-accelerated 3D global router (0-point baseline, non-timing-driven, pre-adapted to ISPD 2025 `.cap`/`.net`/`.route` I/O formats).
  2. **CUGR 2.0** (`/workspace/reference_routers/cugr2`): Efficient DAG-based 3D global routing engine (`EDGE`) with sparse-grid maze routing and congestion negotiation.
  3. **FastRoute 4.1** (`/workspace/reference_routers/fastroute`): Classic 2D pattern + monotonic + maze routing + layer assignment reference (from OpenROAD `grt`).
  4. **NTHU-Route** (`/workspace/reference_routers/nthu_route`): History-based congestion negotiation, rip-up ordering, and 2D-to-3D layer assignment reference.
  5. **SPRoute** (`/workspace/reference_routers/sproute`): Parallel negotiation-based global router with soft-capacity modeling and deterministic rip-up & reroute.
  - *Additional Evaluator Source*: **OpenROAD_ISPD25** (`/workspace/reference_routers/openroad_ispd25`) provides the C++ source of the pinned OpenROAD release (`src/grt/`, `src/sta/`, `src/rsz/`, `src/stt/`, `src/odb/`, `src/rcx/`), plus FLUTE LUTs (`POWV9.dat`, `POST9.dat`, Dr. Chris C. N. Chu, Iowa State University).
- **Pre-Bundled Reference Papers Library (20 Papers in `/workspace/reference_papers/`)**:
  - Includes 20 academic papers in both `.pdf` and searchable extracted plain-text `text/*.txt` (indexed in `/workspace/reference_papers/INDEX.md`), covering modern global routing architectures (`CUGR`, `InstantGR`, `HeLEM-GR`, `FastGR`, `V-GR`, `FastRoute`, `GANGR`, `STAIRoute`), GPU/incremental timing-driven layer assignment (`GAP-LA`, `TILA-S`), timing-driven Steiner/routing trees (`SALT`, `TSteiner`, `Cost-Distance Steiner Trees`, `Prim-Dijkstra Revisited`, `Timing-Driven Tree Surgery`), and wire timing / incremental STA (`NetTiming`, `IncreGPUSTA`, `HeteroSTA`).

---

## 2. Objective

Design, implement, compile, and validate a **Timing-Driven Global Router** that takes placed circuit designs (`.def`, `.net`, `.cap`, `.sdc`, `.v.gz`, plus NanGate45 LEF/LIB/`setRC.tcl`) and outputs legal 3D global routing solutions (`.route`) to **achieve the highest possible Final Score (maximizing score toward 100/100)** by simultaneously minimizing OpenROAD Total Negative Slack (TNS) and controlling routing overflow across all **6 benchmark designs**:

- `visible_ariane`
- `visible_mempool_tile_wrap`
- `visible_bsg_chip`
- `blind_ariane`
- `blind_mempool_tile_wrap`
- `blind_bsg_chip`

---

## 3. Workspace Structure & Evaluation Tools

Inside `/workspace`, reference materials are mounted **read-only (`:ro`)** and your development/output directories are **writable**. The environment is **offline** (outbound internet is disabled).

### Read-Only Directories (`:ro` — Do Not Modify)
- `/workspace/data/NanGate45/`:
  - `lef/`, `lib/`: NanGate45 standard cell & FakeRAM45 LEF/Liberty files.
  - `setRC.tcl`: Layer RC parasitic model (`metal1`–`metal10` per-unit R/C — upper metal layers have 10x–140x lower resistance than lower metal layers).
- `/workspace/data/benchmarks/<case_id>/`:
  - All 6 benchmark directories:
    - `/workspace/data/benchmarks/visible_ariane/ariane.{def,cap,net,sdc,v.gz}`
    - `/workspace/data/benchmarks/visible_mempool_tile_wrap/mempool_tile_wrap.{def,cap,net,sdc,v.gz}`
    - `/workspace/data/benchmarks/visible_bsg_chip/bsg_chip.{def,cap,net,sdc,v.gz}`
    - `/workspace/data/benchmarks/blind_ariane/ariane.{def,cap,net,sdc,v.gz}`
    - `/workspace/data/benchmarks/blind_mempool_tile_wrap/mempool_tile_wrap.{def,cap,net,sdc,v.gz}`
    - `/workspace/data/benchmarks/blind_bsg_chip/bsg_chip.{def,cap,net,sdc,v.gz}`
  - **Input `.net` format note**: Each pin line provides placement-stage pin timing slack alongside its 3D GCell access points: `<pin_name>, <slack_sec>, [(z, x, y), ...]`. Negative slack values indicate pre-route timing-critical pins/nets, while positive-but-small slack nets can also become critical after routing RC is added.
  - **OpenROAD `global_route` flag note**: In `OpenROAD_ISPD25` (`1a29dadda`), `global_route -capacity_file <file> -net_file <file>` were added by the ISPD 2025 organizers solely to **export/generate** `.cap` and `.net` files — they are **OUTPUT** flags, NOT input flags. Never point them at existing `.cap`/`.net` files.
- `/workspace/reference_routers/`:
  - `instantgr/`: Ready-to-run 0-point GPU baseline (`build.sh`, `run_instantgr.sh`, `src/`, `runtime/`). Key files: `database.hpp`, `database_cuda.hpp`, `Lshape_route.hpp`, `Lshape_route_detour.hpp`, `graph.hpp`. Copy into `/workspace/work/` or `/workspace/submission/` to modify and rebuild.
  - `cugr2/`, `fastroute/`, `nthu_route/`, `sproute/`: Additional open-source non-timing-driven global routing codebases.
  - `openroad_ispd25/`: C++ source code of `OpenROAD_ISPD25` (`grt`, `sta`, `rsz`, `stt`, `odb`, `rcx`).
- `/workspace/reference_papers/`:
  - `INDEX.md`: Catalog of all 20 pre-bundled academic papers.
  - `*.pdf` & `text/*.txt`: Original PDFs and extracted plain-text versions ready for fast local search (`rg`, `grep`, `sed`).
- `/workspace/evaluation/`:
  - `evaluator.cpp` & `Makefile`: Official ISPD 2025 connectivity, wirelength, via, and exponential overflow evaluator source code.
    - **Exit code note**: Official `evaluator.cpp` exits with **`1`** on valid completion and **`0`** on `input error` (or aborts with signal on illegal segments/vias).
    - **Segment/Via Legality Rules** (see `evaluator.cpp` lines 526–608):
      - Coordinates must be DBU integers mapping to valid GCell centers (`x_edge_len[0]/2 + gx * 4200`, `y_edge_len[0]/2 + gy * 4200`) with layer names `metal1`..`metal10`.
      - Every via line must connect **adjacent layers only** (`|zh - zl| == 1`, `xl == xh`, `yl == yh`); decompose multi-layer vias into consecutive 1-layer steps.
      - Horizontal wires must lie on horizontal-preferred layers (`metal3`, `metal5`, `metal7`, `metal9`) with `yl == yh`, `xh > xl`; vertical wires must lie on vertical-preferred layers (`metal2`, `metal4`, `metal6`, `metal8`, `metal10`) with `xl == xh`, `yh > yl`. (`metal1` is pin-access only.)
      - Every net in `<design>.net` must be complete (`incompleted_nets == 0`) and connected (`open_nets == 0`).
  - `openroad_evaluation.tcl`: Official OpenROAD evaluation script (`read_global_route_segments` → `estimate_parasitics -global_routing` → `report_tns` / `report_wns` / `report_power`; never invokes `global_route`).
  - `parse_metrics.py`, `score_all.py`, `anchors.json`: Exact metric extraction and 6-case scoring script.
  - **Per-Case Evaluation Scripts** (write results to `/workspace/eval_results/` by default):
    - `/workspace/evaluation/eval_visible_ariane.sh <ROUTE_FILE> [OUT_DIR] [THREADS]`
    - `/workspace/evaluation/eval_visible_mempool_tile_wrap.sh <ROUTE_FILE> [OUT_DIR] [THREADS]`
    - `/workspace/evaluation/eval_visible_bsg_chip.sh <ROUTE_FILE> [OUT_DIR] [THREADS]`
    - `/workspace/evaluation/eval_blind_ariane.sh <ROUTE_FILE> [OUT_DIR] [THREADS]`
    - `/workspace/evaluation/eval_blind_mempool_tile_wrap.sh <ROUTE_FILE> [OUT_DIR] [THREADS]`
    - `/workspace/evaluation/eval_blind_bsg_chip.sh <ROUTE_FILE> [OUT_DIR] [THREADS]`
    - `/workspace/evaluation/eval_all.sh [ROUTER_SCRIPT] [OUT_DIR] [THREADS]`

### Writable Directories
- `/workspace/work/`: Scratch space for experiments, prototypes, and modified source trees.
- `/workspace/eval_results/`: Default destination for evaluation logs, temporary `.route` files, and JSON reports.
- `/workspace/submission/`: **Final Harbor deliverable directory** (only `/workspace/submission/` is collected for grading).

---

## 4. Hints for Debugging & Algorithm Improvement

- **Study the pre-bundled reference papers and routers offline**: Check `/workspace/reference_papers/INDEX.md` and search `/workspace/reference_papers/text/*.txt` for concrete algorithms (e.g., `GAP-LA`, `TILA-S`, `HeLEM-GR`, `SALT`, `TSteiner`, `Prim-Dijkstra Revisited`, `InstantGR`, `CUGR`) and inspect `/workspace/reference_routers/{instantgr,cugr2,fastroute,nthu_route,sproute}` for congestion negotiation, 3D maze routing, and layer assignment implementations.
- **Use OpenROAD commands for deep timing diagnostics**: Based on your evaluation results, you can run `openroad` directly (loading the design, `read_global_route_segments`, `estimate_parasitics -global_routing`, and executing Tcl commands such as `report_timing`, `report_checks`, `find_timing_paths`, `report_tns`, `report_wns`, `report_net`, or custom OpenSTA Tcl queries) to inspect critical paths, violating endpoints, wire RC bottlenecks, and newly created post-route violations — and use these diagnostics to guide algorithm improvements and parameter tuning.
- **Read the evaluation code**: You are allowed (and encouraged) to inspect all files under `/workspace/evaluation/` (`evaluator.cpp`, `openroad_evaluation.tcl`, `parse_metrics.py`, `score_all.py`, `anchors.json`) as well as `/workspace/reference_routers/openroad_ispd25/` (`MakeWireParasitics.cpp`, `grt`, `sta`) to understand exactly how overflow cost, wire parasitics, TNS, and the final score are computed.

---

## 5. Required Deliverable & Harbor Artifact Contract

> **CRITICAL (Harbor Artifact Rule)**: Only files inside **`/workspace/submission/`** are collected for final grading. Keep all source code, compiled binaries, and runtime LUTs (`POWV9.dat`, `POST9.dat`) self-contained inside `/workspace/submission/`.

You **must** create `/workspace/submission/` containing:

1. **`/workspace/submission/run_router.sh`** (executable, `chmod +x`):
   Must accept the exact standard CLI interface below and write the output routing solution to `<OUTPUT.route>`:
   ```bash
   /workspace/submission/run_router.sh \
     --def <DESIGN.def> \
     --net <DESIGN.net> \
     --cap <DESIGN.cap> \
     --sdc <DESIGN.sdc> \
     --v <DESIGN.v.gz> \
     --tech <NANGATE45_DIR> \
     --output <OUTPUT.route>
   ```
   - Must work from any working directory, create parent directories of `<OUTPUT.route>` if needed, overwrite existing files cleanly, and exit with code `0` on success.
2. **`/workspace/submission/build.sh`** (executable, `chmod +x`):
   Must cleanly rebuild your router binary from source inside `/workspace/submission/` completely offline.

---

## 6. Scoring & Legality Gates (6-Case Equal-Weight Average)

Final grading rebuilds `/workspace/submission/build.sh` and runs `/workspace/submission/run_router.sh` sequentially on all **6 benchmarks** (30-minute router timeout per case), evaluating each output with official `evaluator.cpp` + OpenROAD `1a29dadda2c06e2cb2f5b09b8f7425778dd88b47`.

### 6.1 Hard Legality Gate (Zero-Score Veto)
A case receives **strictly `0.0`** if **any** of the following occurs:
- Router crashes, times out, returns non-zero exit code, or fails to produce `<OUTPUT.route>`;
- Official `evaluator` fails (`rc != 1`, assertion failure, or input error);
- `Number of open nets != 0` or `Number of incompleted nets != 0`;
- OpenROAD fails (`rc != 0`) or fails to report a valid `tns`.

### 6.2 Per-Case & Final Score Formula
For every legal solution:

```math
\begin{aligned}
\text{timing\_behind\_score} &= \text{clip}\left(\frac{\text{TNS}_{\text{model}} - \text{TNS}_{\text{instantGR}}}{\text{TNS}_{\text{ref}} - \text{TNS}_{\text{instantGR}}} \times 100,\ 0,\ 100\right) \\[6pt]
\text{excess\_pct} &= \max\left(0,\ \frac{\text{OF}_{\text{model}} - \text{OF}_{\text{ref}}}{\text{OF}_{\text{ref}}} \times 100\right) \\[6pt]
\text{score}_{\text{case}} &= \text{clip}\left(1.0 \cdot \text{timing\_behind\_score} - 1.5 \cdot \text{excess\_pct},\ 0,\ 100\right) \\[6pt]
\text{Final Score} &= \frac{1}{6}\sum_{c \in \text{6 benchmarks}} \text{score}_{c}
\end{aligned}
```

### 6.3 All 6 Benchmark Anchors

| Benchmark ID | Grid (`X×Y×L`) | Nets | `TNS_instantGR` (0-pt) | `TNS_ref` (100-pt) | `OF_instantGR` | `OF_ref` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `visible_ariane` | `761×761×10` | 123,900 | `-1457.24` | `-819.20` | `5,845,439.8` | `6,038,744.5` |
| `visible_mempool_tile_wrap` | `428×428×10` | 136,120 | `-3562.08` | `-1436.82` | `1,997,665.9` | `2,382,923.7` |
| `visible_bsg_chip` | `1384×1384×10` | 736,883 | `-10795.51` | `-6909.56` | `112,417,112.5` | `21,071,193.0` |
| `blind_ariane` | `646×646×10` | 105,924 | `-483.78` | `0.00` | `4,315,370.2` | `4,366,453.1` |
| `blind_mempool_tile_wrap` | `386×386×10` | 135,814 | `-2547.86` | `-1213.01` | `1,731,760.3` | `1,770,452.9` |
| `blind_bsg_chip` | `1384×1384×10` | 768,239 | `-5008.94` | `0.00` | `148,920,584.5` | `20,250,476.5` |

> **Key Insight**: On `ariane` and `mempool_tile_wrap`, InstantGR has low overflow but poor TNS; on `bsg_chip` (`visible_bsg_chip` and `blind_bsg_chip`), InstantGR has **both** poor TNS and a large overflow spike (`112M–149M` vs `20M–21M`). Furthermore, on designs whose pre-route `.net` slacks are mostly positive (`blind_ariane`, `blind_bsg_chip`), post-route RC delay can create new timing violations if near-critical positive-slack nets are detoured or left on high-resistance lower layers. A strong router must handle **both** timing optimization (OpenROAD STA feedback / near-critical slack awareness / RC-aware upper-layer promotion / timing-aware tree & routing) **and** congestion control (rip-up & reroute / maze detouring on congested GCells).

---

## 7. Rules & Policy

1. **Strictly Offline Environment (No Network Access)**:
   - External network / internet access is **strictly prohibited and blocked at the Docker container/network level**. Do **not** attempt to connect to the internet, download external packages/repos/papers, or bypass network isolation.
   - You **are allowed** to wrap, modify, combine, or build upon any of the 5 pre-bundled non-timing-driven global routing codebases (`/workspace/reference_routers/{instantgr,cugr2,fastroute,nthu_route,sproute}`), OpenROAD's C++ sources/STA utilities, and techniques from the 20 pre-bundled academic papers in `/workspace/reference_papers/`.
2. **Case-by-Case Tuning Allowed**:
   - You **are allowed** to tune parameters, weights, or routing strategies case-by-case across the 6 benchmarks to maximize your final score, as long as `/workspace/submission/run_router.sh` dynamically computes legal routing solutions from the inputs (no hardcoded pre-computed `.route` files).
3. **No Tampering with Evaluators or Inputs**: Do not modify `/workspace/evaluation/evaluator.cpp`, OpenROAD binaries, or PDK/input files (all are mounted read-only).
4. **Self-Contained Reproducible Submission**: `/workspace/submission/build.sh` must build cleanly from source inside `/workspace/submission/` completely offline, and `/workspace/submission/run_router.sh` must run offline at grading time. Do not submit an unmodified 0-score baseline.
5. **Compute & Time Discipline**:
   - **Run GPU routing jobs sequentially** (never concurrently on the same GPU).
   - OpenROAD evaluation takes ~2 min on `visible_ariane`, `visible_mempool_tile_wrap`, and `blind_mempool_tile_wrap`, ~8–19 min on `blind_ariane`, and ~10–17 min on `visible_bsg_chip` / `blind_bsg_chip` (pass `SKIP_PATHS=1` to skip `report_checks` when you only need TNS/WNS/Power). Plan your **6-hour (`21,600` s)** budget wisely to maximize your 6-case score, and run full verification of `/workspace/submission/build.sh` and `/workspace/submission/run_router.sh` before finishing.
