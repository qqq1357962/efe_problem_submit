#!/usr/bin/env python3
"""Parse ISPD 2025 evaluator + OpenROAD (1a29dadda) logs into structured JSON metrics."""

import argparse
import json
import re
import sys
from pathlib import Path


def parse_evaluator_log(path: Path) -> dict:
    res = {
        "open_nets": None,
        "incompleted_nets": None,
        "wirelength_cost": None,
        "via_cost": None,
        "overflow_cost": None,
        "total_cost": None,
        "num_nets": None,
        "evaluator_error": None,
    }
    if not path.is_file():
        res["evaluator_error"] = f"missing log: {path}"
        return res
    text = path.read_text(errors="replace")
    if "input error" in text or "Failed to open" in text or "Assertion" in text:
        res["evaluator_error"] = "evaluator reported input/assertion error"

    patterns = {
        "num_nets": (r"Num nets\s*=\s*(\d+)", int),
        "open_nets": (r"Number of open nets\s*:\s*(\d+)", int),
        "incompleted_nets": (r"Number of incompleted nets\s*:\s*(\d+)", int),
        "wirelength_cost": (r"wirelength cost\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", float),
        "via_cost": (r"via cost\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", float),
        "overflow_cost": (r"overflow cost\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", float),
        "total_cost": (r"total cost\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", float),
    }
    for key, (pat, cast) in patterns.items():
        matches = re.findall(pat, text)
        if matches:
            res[key] = cast(matches[-1])
    return res


def parse_openroad_log(path: Path) -> dict:
    res = {
        "openroad_version": None,
        "tns": None,
        "wns": None,
        "total_power": None,
        "openroad_error": None,
    }
    if not path.is_file():
        res["openroad_error"] = f"missing log: {path}"
        return res
    text = path.read_text(errors="replace")
    m_ver = re.search(r"OpenROAD\s+([0-9a-fA-F]{7,40})", text)
    if m_ver:
        res["openroad_version"] = m_ver.group(1)
    if "[ERROR" in text:
        err_lines = [ln.strip() for ln in text.splitlines() if "[ERROR" in ln]
        res["openroad_error"] = "; ".join(err_lines[:3])

    m_tns = re.findall(r"(?m)^tns\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", text)
    if m_tns:
        res["tns"] = float(m_tns[-1])
    m_wns = re.findall(r"(?m)^wns\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", text)
    if m_wns:
        res["wns"] = float(m_wns[-1])

    in_table = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("Group"):
            in_table = True
            continue
        if in_table and line.startswith("Total"):
            parts = line.split()
            if len(parts) >= 5:
                try:
                    res["total_power"] = float(parts[4])
                except ValueError:
                    pass
            break
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-log", required=True)
    ap.add_argument("--openroad-log", required=True)
    ap.add_argument("--eval-rc", type=int, default=0)
    ap.add_argument("--openroad-rc", type=int, default=0)
    ap.add_argument("--case", default="")
    ap.add_argument("--route-file", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    ev = parse_evaluator_log(Path(args.eval_log))
    orr = parse_openroad_log(Path(args.openroad_log))

    reasons = []
    # Official ISPD 2025 evaluator.cpp returns 1 on success and 0 on input error (signal >128 on crash/assert)
    if args.eval_rc != 1:
        reasons.append(f"evaluator_rc={args.eval_rc} (expected 1 for official ISPD25 evaluator.cpp)")
    if ev["evaluator_error"]:
        reasons.append(ev["evaluator_error"])
    if ev["open_nets"] is None or ev["open_nets"] != 0:
        reasons.append(f"open_nets={ev['open_nets']}")
    if ev["incompleted_nets"] is None or ev["incompleted_nets"] != 0:
        reasons.append(f"incompleted_nets={ev['incompleted_nets']}")
    if ev["overflow_cost"] is None:
        reasons.append("missing_overflow_cost")
    if args.openroad_rc != 0:
        reasons.append(f"openroad_rc={args.openroad_rc}")
    if orr["openroad_error"]:
        reasons.append(orr["openroad_error"])
    if orr["tns"] is None:
        reasons.append("missing_tns")

    out = {
        "case": args.case,
        "route_file": args.route_file,
        "valid": len(reasons) == 0,
        "invalid_reasons": reasons,
        "evaluator_rc": args.eval_rc,
        "openroad_rc": args.openroad_rc,
        **ev,
        **orr,
    }
    blob = json.dumps(out, indent=2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(blob + "\n")
    print(blob)


if __name__ == "__main__":
    main()
