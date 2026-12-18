#!/usr/bin/env bash
# Build a clean, single-layer, leak-free local image `efe-timing-gr:v1`
# by scrubbing sensitive contest artifacts and unused CUDA 12.8 bloat from local `37:final`.
set -euo pipefail

SRC_IMAGE="${1:-37:final}"
DST_IMAGE="${2:-efe-timing-gr:v1}"
CID_NAME="efe_scrub_tmp_$$"

cleanup() {
    docker rm -f "$CID_NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[1/3] Running scrub container from ${SRC_IMAGE}..."
docker run --name "$CID_NAME" --entrypoint /bin/bash "$SRC_IMAGE" -c '
set -euo pipefail
rm -rf /app/router /app/OpenROAD_ISPD25 /app/data \
       /usr/local/cuda-12.8 \
       /root/.bash_history /root/.tclsh-history /root/.gitconfig /root/.wget-hsts /root/.nv \
       /tmp/* /var/tmp/*
mkdir -p /workspace
openroad -version
nvcc --version | tail -n 2
'

echo "[2/3] Exporting scrubbed filesystem and importing as single clean layer ${DST_IMAGE}..."
docker export "$CID_NAME" | docker import \
    --change 'ENV PATH=/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin' \
    --change 'ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/opt/or-tools/lib' \
    --change 'ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs' \
    --change 'ENV NVIDIA_VISIBLE_DEVICES=all' \
    --change 'ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility' \
    --change 'ENV CUDA_VERSION=11.8.0' \
    --change 'ENV OPENROAD_ISPD25_COMMIT=1a29dadda2c06e2cb2f5b09b8f7425778dd88b47' \
    --change 'WORKDIR /workspace' \
    --change 'CMD ["/bin/bash"]' \
    - "$DST_IMAGE"

echo "[3/3] Verifying clean image ${DST_IMAGE}..."
docker run --rm --gpus '"device=0"' "$DST_IMAGE" bash -c '
set -euo pipefail
test ! -e /app/router
test ! -e /app/OpenROAD_ISPD25
test ! -e /root/.bash_history
echo "OpenROAD version: $(openroad -version)"
echo "NVCC: $(nvcc --version | tail -n 1)"
echo "G++: $(g++ --version | head -n 1)"
nvidia-smi -L
'
echo "[OK] Clean image ${DST_IMAGE} built and verified."
