#!/usr/bin/env python3
"""Unified 6-case scorer for timing-global-routing-01 (used both locally and by tests/test.sh)."""

import argparse
import json
from pathlib import Path

ALL_CASES = [
    "visible_ariane",
    "visible_mempool_tile_wrap",
    "visible_bsg_chip",
    "blind_ariane",
    "blind_mempool_tile_wrap",
    "blind_bsg_chip",
]


def score_case(metrics: dict, anchor: dict, w1: float, k: float) -> dict:
    if not metrics.get("valid", False):
        return {
            "valid": False,
            "invalid_reasons": metrics.get("invalid_reasons", ["invalid"]),
            "open_nets": metrics.get("open_nets"),
            "incompleted_nets": metrics.get("incompleted_nets"),
            "tns": metrics.get("tns"),
            "overflow_cost": metrics.get("overflow_cost"),
            "timing_behind_score": 0.0,
            "overflow_excess_pct": None,
            "overflow_penalty": None,
            "score": 0.0,
        }

    tns_m = float(metrics["tns"])
    of_m = float(metrics["overflow_cost"])
    tns_i = float(anchor["instantgr"]["tns"])
    tns_r = float(anchor["reference"]["tns"])
    of_r = float(anchor["reference"]["overflow_cost"])

    denom = tns_r - tns_i
    if denom <= 0:
        tbs = 100.0 if tns_m >= tns_r else 0.0
    else:
        tbs = max(0.0, min(100.0, (tns_m - tns_i) / denom * 100.0))

    excess_pct = max(0.0, (of_m - of_r) / of_r * 100.0) if of_r > 0 else 0.0
    penalty = k * excess_pct
    sc = max(0.0, min(100.0, w1 * tbs - penalty))

    return {
        "valid": True,
        "open_nets": metrics.get("open_nets"),
        "incompleted_nets": metrics.get("incompleted_nets"),
        "tns": tns_m,
        "wns": metrics.get("wns"),
        "total_power": metrics.get("total_power"),
        "overflow_cost": of_m,
        "wirelength_cost": metrics.get("wirelength_cost"),
        "via_cost": metrics.get("via_cost"),
        "tns_instantgr": tns_i,
        "tns_ref": tns_r,
        "of_instantgr": anchor["instantgr"]["overflow_cost"],
        "of_ref": of_r,
        "timing_behind_score": round(tbs, 4),
        "overflow_excess_pct": round(excess_pct, 4),
        "overflow_penalty": round(penalty, 4),
        "score": round(sc, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="Directory with <case_id>/<case_id>.metrics.json")
    ap.add_argument("--anchors", default=str(Path(__file__).resolve().parent / "anchors.json"))
    ap.add_argument("--cases", nargs="*", default=ALL_CASES)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--reward-file", default="")
    ap.add_argument("--reward-json", default="")
    args = ap.parse_args()

    anchors = json.loads(Path(args.anchors).read_text())
    w1 = float(anchors["scoring"]["w1"])
    k = float(anchors["scoring"]["overflow_penalty_k"])

    eval_dir = Path(args.eval_dir)
    per_case = {}
    scores = []
    for case_id in args.cases:
        mpath = eval_dir / case_id / f"{case_id}.metrics.json"
        if not mpath.is_file():
            metrics = {"valid": False, "invalid_reasons": [f"missing metrics file: {mpath}"]}
        else:
            metrics = json.loads(mpath.read_text())
        res = score_case(metrics, anchors["cases"][case_id], w1, k)
        per_case[case_id] = res
        scores.append(res["score"])

    final_score = round(sum(scores) / len(scores), 4) if scores else 0.0
    report = {
        "task_id": anchors["task_id"],
        "openroad_commit": anchors["openroad_commit"],
        "formula": anchors["scoring"]["formula"],
        "w1": w1,
        "overflow_penalty_k": k,
        "num_cases": len(args.cases),
        "reward": final_score,
        "final_score": final_score,
        "cases": per_case,
    }
    blob = json.dumps(report, indent=2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(blob + "\n")
    if args.reward_file:
        Path(args.reward_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.reward_file).write_text(f"{final_score:.4f}\n")
    if args.reward_json:
        Path(args.reward_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.reward_json).write_text(blob + "\n")
    print(blob)


if __name__ == "__main__":
    main()
