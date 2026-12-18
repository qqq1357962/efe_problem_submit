# Expert Reference Notes: Timing-Driven Global Routing (`timing-global-routing-01`)

> **Confidential / Offline Evaluation Only** — This document belongs to `solution/` and is hidden from agents during evaluation.

## Problem Core Challenge

The baseline starter (`InstantGR`) is a fast GPU-accelerated global router optimized purely for **wirelength, via count, and overflow** (ISPD 2024 objective). It parses `.cap` and `.net` only for pin coordinates and grid capacities and completely ignores:
- Pin/net timing slacks (`.net` per-pin slack values and `.sdc` timing constraints);
- Layer-dependent RC parasitics (`NanGate45/setRC.tcl`: lower metals `metal1`-`metal3` have ~30x–140x higher per-unit resistance than upper metals `metal7`-`metal10`!);
- Elmore delay sensitivity along timing-critical nets and paths;
- Balancing timing criticality (direct routes + low-resistance upper metal layer promotion + Steiner topology balancing) against routing congestion/overflow cost (`exp(0.5 * overflow)`).

## Key Algorithmic Levers for High QoR

1. **Timing Criticality & Net Weighting**:
   - Extract per-pin / per-net timing slack from `.net` (or run an internal static timing analyzer / OpenROAD STA pre-pass using `.def`, `.sdc`, `.lib`, `.lef`, `setRC.tcl`) to identify negative-slack nets and path-level criticality.
   - Weight critical nets and critical sink pins smoothly rather than with an all-or-nothing threshold, so heavily negative paths receive priority while mildly critical nets do not explode congestion.
2. **Timing-Driven Steiner Tree / Topology Construction**:
   - Standard FLUTE minimizes total wirelength (which can create long source-to-critical-sink detours on high-fanout nets).
   - For timing-critical multi-pin nets, use shallow-light trees (e.g., SALT / Prim-Dijkstra / Elmore-delay-guided tree construction) to minimize source-to-critical-sink path length and downstream capacitance.
3. **RC-Aware Layer Assignment & Promotion**:
   - In NanGate45 (`setRC.tcl`), `metal1`-`metal3` resistance is `3.57e-3` to `5.43e-3 kOhm/um`, `metal4`-`metal6` is `1.50e-3`, `metal7`-`metal8` is `1.875e-4`, and `metal9`-`metal10` is `3.75e-5`.
   - Promoting long, timing-critical net segments onto higher metal layers (`metal5`–`metal10`) dramatically reduces wire RC delay and TNS, while keeping short/non-critical nets on lower metals to preserve upper-layer capacity and prevent exponential overflow blow-up.
4. **Congestion-Aware Rip-up and Reroute (R&R) with Timing Protection**:
   - Route timing-critical nets early with low detour tolerance and higher overflow priority;
   - During R&R / maze detouring, preferentially rip up and detour non-critical nets out of congested GCells so overflow stays at or below reference levels without degrading critical-net timing.
5. **Handling Diverse Benchmark Regimes**:
   - `blind_ariane`, `blind_mempool_tile_wrap`, and `blind_bsg_chip` differ substantially in grid dimensions, clock constraints, congestion hotspots, and pre-route slack distributions from `visible_*` (for example, `blind_ariane` and `blind_bsg_chip` have mostly positive pre-route slacks, so protecting near-critical positive-slack nets and/or integrating OpenROAD STA feedback is crucial to prevent new post-route timing violations).
   - Both general normalized policies and case-by-case parameter adaptation are effective levers for maximizing the 6-case score.
