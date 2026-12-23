# Codex CLI Strictly-Offline Evaluation Harness (v2, 6-Hour Budget)

This directory contains the offline Codex CLI harness for `timing-global-routing-01` (v2).

## Hardware / Kernel-Level Network Isolation

1. **Zero Internet Route (`--internal` Docker Bridge)**:
   - The agent container attaches **only** to `efe_offline_net` (`docker network create --internal`), so the Linux kernel has **no default route** to external IPs and `--dns 127.0.0.1` disables DNS resolution.
2. **Single-Host API Allowlist Sidecar (`api_allowlist_proxy.py`)**:
   - A separate dual-homed sidecar container (`*_apiproxy`) forwards **only** `CONNECT api.tokenwave.us:443` for Codex API calls and returns `403 Forbidden` for every other host/port (GitHub, arXiv, PyPI, Google, arbitrary IPs, plain HTTP).
3. **Physical Read-Only Input Protection**:
   - `/workspace/data`, `/workspace/evaluation`, `/workspace/reference_routers` (5 non-timing GR codebases + `openroad_ispd25`), `/workspace/reference_papers` (20 papers PDF + extracted text), `/workspace/instruction.md`, and `/workspace/README.md` are mounted **read-only (`:ro`)**.
   - `tests/` and `solution/` are **never mounted**.

## Usage

```bash
export TOKENWAVE_API_KEY="sk-..."
DETACH=1 bash /data/ssd/lxiao23/edabench/timing-global-routing-01-v2/codex_harness/run_codex_v2_offline.sh
```
