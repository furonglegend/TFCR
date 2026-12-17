"""Diagnose the recursive family from full predicted traces.

The dumps from eval_bank.py keep the whole output for one family, so the
recursion invariants can be re-derived from the predicted trace itself.  A
trace is internally consistent when every row doubles the previous stock,
adds the buyer bit and adds the charge to the running total, and the price
ratio is the charge to stock ratio that must stay constant across rows.  A
consistent trace can still end on a wrong total, which is the failure that
the preserved rows of the alignment describe, so consistency and correctness
are counted separately.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(TA, "results")
OUT = os.path.join(TA, "analysis", "apples_diagnosis.json")
AP = "632_A. Grandma Laura and Apples"
ROW = re.compile(r"\[\s*(-?\d+(?:\s*,\s*-?\d+){5})\s*\]")
ARMS = ["L", "canonical", "sym", "cf", "cors", "trace"]


def parse_rows(text):
    return [[int(x) for x in m.group(1).split(",")] for m in ROW.finditer(text or "")]


def analyze(text):
    w = parse_rows(text)
    if len(w) < 3:
        return None
    slips, ratio, bad_ratio = [], None, False
    prev_stock, prev_total = w[0][3], w[0][5]
    for i, (pos, bit, double, stock, charge, total) in enumerate(w[1:], start=1):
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
    for arm in ARMS:
        p = os.path.join(RES, "apples_%s.json" % arm)
        if not os.path.exists(p):
            print(arm, "missing")
            continue
        rs = [r for r in json.load(open(p, encoding="utf-8"))["results"] if r["family"] == AP]
        pairs = [(r, analyze(r.get("text"))) for r in rs]
        good = [(r, s) for r, s in pairs if s]
        consistent = [(r, s) for r, s in good if not s["slips"] and not s["bad_ratio"]]
        one = [(r, s) for r, s in good if len(s["slips"]) == 1]
        multi = [(r, s) for r, s in good if len(s["slips"]) > 1]
        rec = {"n": len(rs), "correct": sum(r["ok"] for r in rs),
               "parsed": len(good), "consistent": len(consistent),
               "consistent_and_correct": sum(r["ok"] for r, _ in consistent),
               "one_slip": len(one), "multi_slip": len(multi),
               "price_ratio_broken": sum(1 for _, s in good if s["bad_ratio"])}
        out[arm] = rec
        print(arm, json.dumps(rec))
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
