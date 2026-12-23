# Official reproducible self-contained Harbor Dockerfile for timing-global-routing-01 (v2)
# Build from the task root directory:
#   docker build -t efe-timing-gr:v2 -f environment/Dockerfile .
# Note: Only workspace/ and instruction.md are copied into the image; tests/ and solution/
# are NEVER copied into the agent image (use .dockerignore or explicit COPY below).

FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC \
    PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/opt/or-tools/lib \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    git \
    ninja-build \
    pkg-config \
    python3 \
    python3-pip \
    python3-dev \
    tcl8.6-dev \
    tcl-tclreadline \
    zlib1g-dev \
    libboost-all-dev \
    libeigen3-dev \
    libspdlog-dev \
    swig \
    bison \
    flex \
    libreadline-dev \
    libgl1 \
    qtbase5-dev \
    libqt5charts5-dev \
    time \
    jq \
    bc \
    && rm -rf /var/lib/apt/lists/*

# Build exact ISPD 2025 official OpenROAD evaluator commit:
# Repo: https://github.com/liangrj2014/OpenROAD_ISPD25.git
# Commit: 1a29dadda2c06e2cb2f5b09b8f7425778dd88b47
ARG OPENROAD_COMMIT=1a29dadda2c06e2cb2f5b09b8f7425778dd88b47
RUN git clone --recursive https://github.com/liangrj2014/OpenROAD_ISPD25.git /tmp/OpenROAD_ISPD25 && \
    cd /tmp/OpenROAD_ISPD25 && \
    git checkout ${OPENROAD_COMMIT} && \
    git submodule update --init --recursive && \
    ./etc/DependencyInstaller.sh -base && \
    ./etc/DependencyInstaller.sh -common -prefix=/opt && \
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_SYSTEM_BOOST=ON && \
    cmake --build build -j "$(nproc)" && \
    cmake --install build && \
    rm -rf /tmp/OpenROAD_ISPD25

# Verify exact OpenROAD commit hash
RUN openroad -version | grep -q "${OPENROAD_COMMIT}"

# Stage public workspace assets ONLY (NEVER tests/ or solution/)
WORKDIR /workspace
COPY instruction.md /workspace/instruction.md
COPY workspace/README.md /workspace/README.md
COPY workspace/data /workspace/data
COPY workspace/evaluation /workspace/evaluation
COPY workspace/reference_routers /workspace/reference_routers
COPY workspace/reference_papers /workspace/reference_papers

# Pre-build official evaluator and InstantGR 0-point baseline, then lock reference/data read-only
RUN make -C /workspace/evaluation clean evaluator && \
    bash /workspace/reference_routers/instantgr/build.sh && \
    mkdir -p /workspace/work /workspace/submission /workspace/eval_results && \
    chmod -R a-w /workspace/data /workspace/evaluation /workspace/reference_routers /workspace/reference_papers /workspace/instruction.md /workspace/README.md

CMD ["/bin/bash"]
