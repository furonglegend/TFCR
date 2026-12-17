"""Build the allocation pool from the measured per-type error of a policy.

The inputs are the probe evals of one adapter on the five view type banks.
Each type gets a quota from the rule

    q_g proportional to max(error_g, floor),  n_g = q_g * B / mean_len_g

so a type that the policy already handles keeps only the floor share, and the
tokens go to the types that fail.  Views are drawn per family so the mix is
uniform across families.  The output is a ready pool for train_alloc.py.
"""
import argparse
import glob
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(TA, "results")
DATA = os.path.join(TA, "data")


def macro(path):
    d = json.load(open(path, encoding="utf-8"))
    fam = d["summary"]["by_family"]
    return sum(v["acc"] for v in fam.values()) / max(1, len(fam)) / 100.0


def load_pool():
    return [json.loads(l) for l in open(os.path.join(DATA, "train", "pool.jsonl"), encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="probe_cors")
    ap.add_argument("--budget", type=int, default=1200000)
    ap.add_argument("--floor", type=float, default=0.05)
    ap.add_argument("--adapt", action="store_true", help="also use the adapt-two-field error")
    ap.add_argument("--out", default=os.path.join(DATA, "pools", "alloc.jsonl"))
    args = ap.parse_args()

    errs = {}
    errs["canonical"] = 1.0 - macro(os.path.join(RES, "g2W_cors_nat.json"))
    errs["counterfactual"] = 1.0 - macro(os.path.join(RES, "g2W_cors_dev.json"))
    two = os.path.join(RES, "g2W_cors_two.json")
    errs["compositional"] = (1.0 - macro(two)) if os.path.exists(two) else errs["counterfactual"]
    errs["symmetry"] = 1.0 - macro(os.path.join(RES, args.prefix + "_sym.json"))
    errs["neutral"] = 1.0 - macro(os.path.join(RES, args.prefix + "_neu.json"))
    pool = load_pool()
    lens = {}
    for t in errs:
        rows = [r for r in pool if r["view_type"] == t]
        mean_chars = sum(len(r["target_text"]) for r in rows) / max(1, len(rows))
        lens[t] = max(1.0, mean_chars / 4.0)
    w = {t: max(errs[t], args.floor) for t in errs}
    z = sum(w.values())
    q = {t: w[t] / z for t in errs}
    n = {t: int(args.budget * q[t] / lens[t]) for t in errs}
    rng = random.Random(17)
    by_type = {}
    for t in errs:
        rows = [r for r in pool if r["view_type"] == t]
        by_type[t] = rows
        if len(rows) > n[t]:
            by_type[t] = rng.sample(rows, n[t])
    out = []
    for t, rows in by_type.items():
        out += rows
    rng.shuffle(out)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    est = sum(len(r["target_text"]) / 4.0 for r in out)
    print(json.dumps({"error": {k: round(v, 3) for k, v in errs.items()},
                     "quota": n, "pool_rows": len(out), "est_tokens": int(est)},
                    indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
