# EDA First Exam (EFE) Problem Submission — `timing-global-routing-01` (`v2` Offline Branch)

> **Branch**: `v2` (**Strictly Offline Edition** — external internet disabled at container/network level; all 5 non-timing GR codebases & 20 reference papers pre-bundled locally)  
> **Stage**: Physical Design — Global Routing (`Routing`)  
> **Difficulty**: Hard (`L3` — EDA Tool Source Modification, Compilation & Multi-Objective Optimization)  
> **Time Budget**: `6 hours` (`21,600` seconds)  
> **Citation**: Adapted from the **ISPD 2025 Contest on Timing- and Power-Driven Global Routing** (evaluated with official `OpenROAD_ISPD25` commit `1a29dadda2c06e2cb2f5b09b8f7425778dd88b47` and official `evaluator.cpp`).

## What Changed in `v2` (Offline Edition)

1. **Kernel + Proxy Hardware-Level Network Isolation** (`codex_harness/run_codex_v2_offline.sh` + `api_allowlist_proxy.py`):
   - The agent container attaches **only** to a Docker `--internal` bridge network (`efe_offline_net`, zero external routing table) with `--dns 127.0.0.1`.
   - A separate dual-homed allowlist proxy sidecar permits **only** `CONNECT api.tokenwave.us:443` for LLM API calls and returns `403 Forbidden` for all other hosts/ports.
2. **5 Pre-Bundled Non-Timing-Driven Global Routing Reference Codebases** (`workspace/reference_routers/`):
   - `instantgr/` (GPU 3D GR, 0-point baseline), `cugr2/` (CUGR 2.0 `EDGE` DAG-based 3D GR), `fastroute/` (OpenROAD FastRoute 4.1), `nthu_route/` (NTHU-Route history-based negotiation & layer assignment), `sproute/` (parallel negotiation-based GR), plus `openroad_ispd25/` evaluator C++ source.
3. **20 Pre-Bundled Academic Reference Papers** (`workspace/reference_papers/`):
   - Includes both original `.pdf` and searchable extracted `text/*.txt` (cataloged in [INDEX.md](timing-global-routing-01/workspace/reference_papers/INDEX.md)), covering modern GR (`CUGR`, `InstantGR`, `HeLEM-GR`, `FastGR`, `V-GR`, `FastRoute 4.1`, `Obstacle-Avoiding GR`, `GANGR`, `STAIRoute`), timing-driven layer assignment (`GAP-LA`, `TILA-S`), timing-driven Steiner/routing trees (`SALT`, `TSteiner`, `Cost-Distance Steiner Trees`, `Prim-Dijkstra Revisited`, `Timing-Driven Tree Surgery`), and wire timing / incremental STA (`NetTiming`, `GR-DR Timing Consistency`, `IncreGPUSTA`, `HeteroSTA`).

## Scoring & Calibration

```math
\begin{aligned}
\text{timing\_behind\_score} &= \text{clip}\left(\frac{\text{TNS}_{\text{model}} - \text{TNS}_{\text{instantGR}}}{\text{TNS}_{\text{ref}} - \text{TNS}_{\text{instantGR}}} \times 100,\ 0,\ 100\right) \\[6pt]
\text{excess\_pct} &= \max\left(0,\ \frac{\text{OF}_{\text{model}} - \text{OF}_{\text{ref}}}{\text{OF}_{\text{ref}}} \times 100\right) \\[6pt]
\text{score}_{\text{case}} &= \text{clip}\left(1.0 \cdot \text{timing\_behind\_score} - 1.5 \cdot \text{excess\_pct},\ 0,\ 100\right) \\[6pt]
\text{Final Score} &= \frac{1}{6}\sum_{c \in \text{6 benchmarks}} \text{score}_{c}
\end{aligned}
```

- **Anchor Calibration**: Unmodified `InstantGR` = `0.00 / 100`; Expert Reference (`solution/ref_router.tar.gz`, verified in `solution/report.json`) = `100.00 / 100`.
- **Benchmark Data Setup**: See [workspace/data/benchmarks/README.md](timing-global-routing-01/workspace/data/benchmarks/README.md) for placing the 6 ISPD 2025 designs (~2.4 GB, excluded from Git).
