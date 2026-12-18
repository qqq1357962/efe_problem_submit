# ISPD 2025 Benchmark Data Placement

Because the 6 ISPD 2025 benchmark designs total **~2.4 GB** (and individual `bsg_chip.def` / `bsg_chip.net` files exceed GitHub's 100 MB single-file limit), the raw benchmark files are not tracked in Git.

Before building the Docker image or running local evaluation, place the 6 official ISPD 2025 benchmarks (`visible` and `blind` splits for `ariane`, `mempool_tile_wrap`, `bsg_chip`) under this directory with the exact structure below:

```text
benchmarks/
├── visible_ariane/
│   ├── ariane.cap
│   ├── ariane.def
│   ├── ariane.net
│   ├── ariane.sdc
│   └── ariane.v.gz
├── visible_mempool_tile_wrap/
│   ├── mempool_tile_wrap.cap
│   ├── mempool_tile_wrap.def
│   ├── mempool_tile_wrap.net
│   ├── mempool_tile_wrap.sdc
│   └── mempool_tile_wrap.v.gz
├── visible_bsg_chip/
│   ├── bsg_chip.cap
│   ├── bsg_chip.def
│   ├── bsg_chip.net
│   ├── bsg_chip.sdc
│   └── bsg_chip.v.gz
├── blind_ariane/
│   ├── ariane.cap
│   ├── ariane.def
│   ├── ariane.net
│   ├── ariane.sdc
│   └── ariane.v.gz
├── blind_mempool_tile_wrap/
│   ├── mempool_tile_wrap.cap
│   ├── mempool_tile_wrap.def
│   ├── mempool_tile_wrap.net
│   ├── mempool_tile_wrap.sdc
│   └── mempool_tile_wrap.v.gz
└── blind_bsg_chip/
    ├── bsg_chip.cap
    ├── bsg_chip.def
    ├── bsg_chip.net
    ├── bsg_chip.sdc
    └── bsg_chip.v.gz
```

## Source Citation
Official benchmarks from the **ISPD 2025 Contest on Timing- and Power-Driven Global Routing** (paired with `NanGate45` PDK already included in `../NanGate45/`).
