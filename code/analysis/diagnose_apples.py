#!/usr/bin/env python3
"""Diagnose the Apples failure mode from stored counterfactual predictions.

The recursion doubles the stock at every step, so one numeric slip propagates.
This script re-derives the recursion invariants from the predicted trace and
separates three outcomes: an internally consistent trace, a single slip, and
multiple slips.  It also checks the global invariant that the charge to stock
ratio is the same in every row, which is the integer half of the price.
"""
import glob
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"E:\pyproject\rldata"
AP = "632_A. Grandma Laura and Apples"
ROW = re.compile(r"\[\s*(-?\d+(?:\s*,\s*-?\d+){5})\s*\]")
ARMS = [("L", "cf_eval_L__*.json"),
        ("sym", "cf_eval_sym_s17__*.json"),
        ("cfonly", "cf_eval_cfonly_s17__*.json"),
        ("cors", "cf_eval_cors_s17__*.json"),
        ("data", "cf_eval_data_s17__*.json")]


def parse_rows(text):
    return [[int(x) for x in m.group(1).split(",")] for m in ROW.finditer(text)]


def analyze(text):
    """Return the slip rows and whether the price ratio stays constant."""
    w = parse_rows(text)
    if len(w) < 3:
        return None
    slips, ratio, bad_ratio = [], None, False
    prev_stock, prev_total = None, None
    for i, (pos, bit, double, stock, charge, total) in enumerate(w):
        if i == 0:
            prev_stock, prev_total = stock, total
            continue
        if double != 2 * prev_stock or stock != double + bit or total != prev_total + charge:
            slips.append(i)
        if stock > 0:
            q = charge / stock
            if ratio is None:
                ratio = q
            elif abs(q - ratio) > 1e-9:
                bad_ratio = True
        prev_stock, prev_total = stock, total
    return {"rows": len(w), "slips": slips, "bad_ratio": bad_ratio}


def main():
    out = {}
    for arm, pat in ARMS:
        hits = glob.glob(os.path.join(ROOT, "results", "orbit_x_v2_remote", pat))
        if not hits:
            print(arm, "missing")
            continue
        rs = [r for r in json.load(open(hits[0], encoding="utf-8"))["results"]
              if r["family"] == AP]
        pairs = [(r, analyze(r["text"])) for r in rs]
        good = [(r, s) for r, s in pairs if s]
        consistent = [(r, s) for r, s in good if not s["slips"] and not s["bad_ratio"]]
        one = [(r, s) for r, s in good if len(s["slips"]) == 1]
        multi = [(r, s) for r, s in good if len(s["slips"]) > 1]
        rel = sorted(abs(r["pred"] - int(r["gold"])) / max(1, int(r["gold"]))
                     for r in rs if isinstance(r.get("pred"), (int, float)))
        rec = {"n": len(rs), "correct": sum(r["ok"] for r in rs),
               "consistent": len(consistent),
               "consistent_and_correct": sum(r["ok"] for r, _ in consistent),
               "one_slip": len(one), "multi_slip": len(multi),
               "price_ratio_broken": sum(1 for _, s in good if s["bad_ratio"]),
               "median_relative_error": round(rel[len(rel) // 2], 4) if rel else None,
               "first_slip_row": {i: sum(1 for _, s in one if s["slips"][0] == i)
                                  for i in sorted({s["slips"][0] for _, s in one})}}
        out[arm] = rec
        print(arm, json.dumps(rec, ensure_ascii=False))
    dst = os.path.join(ROOT, "tracealloc", "analysis", "apples_diagnosis.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(out, open(dst, "w", encoding="utf-8"), indent=2)
    print("wrote", dst)


if __name__ == "__main__":
    main()
