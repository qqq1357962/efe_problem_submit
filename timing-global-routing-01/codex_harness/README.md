# Codex CLI Blind-Run Harness (5-Hour Budget, v2)

This directory contains the isolated Codex CLI setup for running a **5-hour (`18,000` s)** blind evaluation of `timing-global-routing-01` inside a physically isolated `efe-timing-gr:v1` Docker container.

## Key Isolation Guarantees

1. **Physical Read-Only Input Protection**:
   - `/workspace/data`, `/workspace/evaluation`, `/workspace/reference_routers`, `/workspace/instruction.md`, and `/workspace/README.md` are mounted **read-only (`:ro`)**.
   - Only `/workspace/work`, `/workspace/submission`, and `/workspace/eval_results` (backed by `/data/ssd/lxiao23/edabench_exp/codex_workspace_v2`) are writable.
   - `tests/`, `tests/blind_data/`, `solution/` (including `solution/ref_router.tar.gz`), and offline calibration files are **never mounted** into the Codex container.
2. **Host Codex Binary Reuse**:
   - Mounts host Node.js + `codex` read-only at `/opt/node`.
3. **API Key Hygiene**:
   - `TOKENWAVE_API_KEY` is passed via environment variable at launch time only and never written to the Harbor package.
4. **5-Hour Wall-Clock Budget**:
   - Enforced via `timeout 18000` (5 hours).

## Usage

```bash
export TOKENWAVE_API_KEY="sk-..."
# Foreground or detached (DETACH=1):
DETACH=1 bash /data/ssd/lxiao23/edabench/timing-global-routing-01/codex_harness/run_codex_5h.sh
```

After completion, grade `/data/ssd/lxiao23/edabench_exp/codex_workspace_v2/submission` on the hidden blind benchmarks:

```bash
bash /data/ssd/lxiao23/edabench/timing-global-routing-01/tests/test.sh \
  /data/ssd/lxiao23/edabench_exp/codex_workspace_v2/submission
```
