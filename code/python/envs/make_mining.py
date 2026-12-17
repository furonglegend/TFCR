"""Build the mining bank for failure driven allocation.

The bank is drawn from the family samplers and every instance is certified
by the solver.  Instances are rejected when their structure hash already
appears in the training pools or in any development, held-out or natural
bank, so a probe on this bank measures the policy on instances that belong
to no split of the evaluation.  The probe result ranks instances, and the
allocation pool keeps the ones the policy fails on.
"""
import argparse
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import families as legacy  # noqa: E402
import registry as reg  # noqa: E402
import samplers  # noqa: E402

TA = os.path.dirname(os.path.dirname(HERE))
V1 = os.path.join(os.path.dirname(TA), "paper_cors_v1", "python", "data")


def shrink(v):
    return hashlib.sha256((v["family"] + json.dumps(v["instance"], sort_keys=True))
                          .encode("utf-8")).hexdigest()


def inst_from_row(row):
    for key in ("canonical_input", "instance"):
        if isinstance(row.get(key), dict):
            return row[key]
    for m in row.get("messages") or []:
        c = m.get("content") or ""
        k = c.rfind("INSTANCE: ")
        if k >= 0:
            try:
                return json.loads(c[k + len("INSTANCE: "):])
            except Exception:
                return None
    return None


def seen_structures():
    seen = set()
    paths = []
    for root in (os.path.join(TA, "data", "pools"), os.path.join(TA, "data", "banks"),
                 os.path.join(TA, "data", "train")):
        if not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            if name.endswith(".jsonl"):
                paths.append(os.path.join(root, name))
    for p in paths:
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            fam = row.get("family")
            if fam not in reg.ALL:
                continue
            for key in ("canonical_input", "edited_input", "instance"):
                x = row.get(key)
                if isinstance(x, dict):
                    seen.add(shrink({"family": fam, "instance": x}))
            x = inst_from_row(row)
            if isinstance(x, dict):
                seen.add(shrink({"family": fam, "instance": x}))
    return seen, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=120)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--out", default=os.path.join(TA, "data", "mining", "bank.jsonl"))
    args = ap.parse_args()

    refs = [os.path.join(V1, "pools", "cors_pool_s17.jsonl"),
            os.path.join(V1, "cf_dev", "roots.blind.jsonl")]
    tpl = reg.load_legacy_templates([p for p in refs if os.path.exists(p)])
    missing = [f for f in reg.LEGACY if f not in tpl]
    if missing:
        print("missing templates", missing)
        return 2
    seen, paths = seen_structures()
    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    stats = {"seen_rows": len(seen), "files": len(paths), "by_family": {}}
    n_out = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for family in reg.ALL:
            got = 0
            tries = 0
            while got < args.per_family and tries < args.per_family * 200:
                tries += 1
                x = samplers.sample(family, rng)
                if not samplers.valid(family, x):
                    continue
                h = shrink({"family": family, "instance": x})
                if h in seen:
                    continue
                seen.add(h)
                t = reg.solve(family, x)
                msgs = reg.messages_for(family, x, tpl)
                rec = {"record_id": "mine_%s_%03d" % (family.split("_")[0], got),
                       "family": family, "view_type": "canonical", "split": "mining",
                       "instance": x, "messages": msgs,
                       "target_text": reg.target_text(t), "gold": t["answer"]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                got += 1
                n_out += 1
            stats["by_family"][family] = got
    stats["rows"] = n_out
    with open(os.path.join(os.path.dirname(args.out), "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
