"""Build the instance level allocation pools from a mining probe.

Two pools share one construction and differ only in which roots they keep.
The failure pool keeps the roots whose canonical prompt the probed policy
misses, up to a cap per family.  The random pool draws the same number
of roots per family uniformly from the mining bank, so the pair isolates
the allocation signal from the amount of data, the view mix and the token
budget.  Views are built exactly as in the training pool, with solver
certified traces and the changed state mask.
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TA = os.path.dirname(os.path.dirname(HERE))

import build_pools as bp  # noqa: E402
import registry as reg  # noqa: E402


def _call(fn, family, x, rng, j, tries=6):
    for t in range(tries):
        try:
            return fn(family, x, rng, j + 10 * t)
        except Exception:
            continue
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--bank", default=os.path.join(TA, "data", "mining", "bank.jsonl"))
    ap.add_argument("--cap", type=int, default=60)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--kind", choices=("fail", "random"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--symmetry", type=int, default=3)
    ap.add_argument("--counterfactual", type=int, default=2)
    ap.add_argument("--neutral", type=int, default=1)
    ap.add_argument("--compositional", type=int, default=1)
    args = ap.parse_args()

    refs = [os.path.join(bp.V1, "pools", "cors_pool_s17.jsonl"),
            os.path.join(bp.V1, "cf_dev", "roots.blind.jsonl")]
    bp.TEMPLATES = reg.load_legacy_templates([p for p in refs if os.path.exists(p)])
    missing = [f for f in reg.LEGACY if f not in bp.TEMPLATES]
    if missing:
        print("missing templates", missing)
        return 2

    probe = json.load(open(args.probe, encoding="utf-8"))
    ok = {r["record_id"]: int(bool(r.get("ok"))) for r in probe["results"] if r.get("record_id")}
    bank = [json.loads(l) for l in open(args.bank, encoding="utf-8") if l.strip()]
    by_family = defaultdict(list)
    for row in bank:
        by_family[row["family"]].append(row)

    rng = random.Random(args.seed)
    chosen = {}
    for family, rows in by_family.items():
        fails = [r for r in rows if not ok.get(r["record_id"], 1)]
        fails.sort(key=lambda r: r["record_id"])
        n_keep = min(len(fails), args.cap)
        if args.kind == "fail":
            keep = fails[:n_keep]
        else:
            keep = rng.sample(rows, min(n_keep, len(rows)))
        chosen[family] = keep
    n_roots = sum(len(v) for v in chosen.values())

    recs = []
    seen = set()
    for family, rows in chosen.items():
        for k, row in enumerate(rows):
            x = bp.inst_from_row(row) if hasattr(bp, "inst_from_row") else row.get("instance")
            if not isinstance(x, dict):
                continue
            root_id = "%s_%s_r%03d" % (family.split("_")[0], args.kind, k)
            base = reg.solve(family, x)
            bp.write_record(recs, family, root_id, "canonical", {"type": "identity"},
                            x, x, base, base, "same", "train", args.seed)
            for j in range(args.symmetry):
                y, meta = _call(reg.symmetry, family, x, rng, j)
                if y is None:
                    continue
                bp.write_record(recs, family, root_id, "symmetry", meta, x, y,
                                base, reg.solve(family, y), "same", "train", args.seed)
            for j in range(args.counterfactual):
                y, meta = _call(reg.counterfactual, family, x, rng, j)
                if y is None:
                    continue
                bp.write_record(recs, family, root_id, "counterfactual", meta, x, y,
                                base, reg.solve(family, y), "change", "train", args.seed)
            for j in range(args.neutral):
                y, meta = _call(reg.neutral, family, x, rng, j)
                if y is None:
                    y, meta = _call(reg.symmetry, family, x, rng, 90 + j)
                if y is None:
                    continue
                bp.write_record(recs, family, root_id, "neutral", meta, x, y,
                                base, reg.solve(family, y), "same", "train", args.seed)
            for j in range(args.compositional):
                y, meta = _call(reg.counterfactual2, family, x, rng, j)
                if y is None:
                    continue
                bp.write_record(recs, family, root_id, "compositional", meta, x, y,
                                base, reg.solve(family, y), "change", "train", args.seed)
    keep = []
    for r in recs:
        if r["content_hash"] in seen:
            continue
        seen.add(r["content_hash"])
        keep.append(r)
    rng.shuffle(keep)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"kind": args.kind, "roots": n_roots,
                      "roots_by_family": {f: len(v) for f, v in chosen.items()},
                      "rows": len(keep), "by_view": dict(Counter(r["view_type"] for r in keep)),
                      "dropped_duplicates": len(recs) - len(keep)}, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
