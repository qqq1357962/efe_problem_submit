# Evaluation Environment (`timing-global-routing-01`)

## Pinned Tool Versions

| Component | Version / Pin |
| :--- | :--- |
| Base OS | Ubuntu 22.04 LTS (`glibc 2.35`, `GLIBCXX_3.4.29`) |
| GPU Toolchain | CUDA Toolkit `11.8.0` (`nvcc 11.8.89`, supports RTX 3090 `sm_86`, A100 `sm_80`) |
| C++ Compiler | `g++ 11.4.0` (C++17, OpenMP) |
| Build Tools | `cmake 3.24.2`, `make` |
| Python | `Python 3.10` |
| **OpenROAD (Official ISPD 2025 Evaluator)** | Repo: `https://github.com/liangrj2014/OpenROAD_ISPD25.git`<br>Commit: **`1a29dadda2c06e2cb2f5b09b8f7425778dd88b47`** |
| PDK / RC Parasitics | NanGate45 (`NangateOpenCellLibrary_typical.lib`, 12 `fakeram45_*.lib/.lef`, `setRC.tcl`) |

## Building the Container

### Option A: Clean Local Build (Fast, Using Existing Local OpenROAD Image)
On the development server where `37:final` already contains the prebuilt OpenROAD commit `1a29dadda2c06e2cb2f5b09b8f7425778dd88b47`:
```bash
./build_clean_local_image.sh 37:final efe-timing-gr:v1
```
This scrubs all legacy contest directories (`/app/router`, `/app/OpenROAD_ISPD25`), shell histories, and unused CUDA 12.8 files, then exports and imports a single clean image layer `efe-timing-gr:v1`.

### Option B: Portable From-Source Build (External Harbor Servers)
```bash
docker build -t efe-timing-gr:v1 -f Dockerfile .
```
(If behind a corporate/university proxy, pass `--build-arg http_proxy=... --build-arg https_proxy=...`.)

## Running an Experiment Container (with GPU & Read-Only Input Protection)
```bash
TASK_ROOT=/data/ssd/lxiao23/edabench/timing-global-routing-01
WORK_DIR=/data/ssd/lxiao23/edabench_exp/codex_workspace_v2
mkdir -p "$WORK_DIR"/{work,submission,eval_results,data,evaluation,reference_routers}
touch "$WORK_DIR/instruction.md" "$WORK_DIR/README.md"

docker run --gpus '"device=0"' --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -it --rm \
  -v "$WORK_DIR:/workspace" \
  -v "$TASK_ROOT/workspace/data:/workspace/data:ro" \
  -v "$TASK_ROOT/workspace/evaluation:/workspace/evaluation:ro" \
  -v "$TASK_ROOT/workspace/reference_routers:/workspace/reference_routers:ro" \
  -v "$TASK_ROOT/instruction.md:/workspace/instruction.md:ro" \
  -v "$TASK_ROOT/workspace/README.md:/workspace/README.md:ro" \
  efe-timing-gr:v1 /bin/bash
```
