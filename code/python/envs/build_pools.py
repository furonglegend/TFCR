"""Build the six-family TRACE-ALLOC pools and evaluation banks.

Training records carry the full schema: the rendered messages, the target
text, the view type, the solver-certified answer change, the changed-state
mask and the dependency mask.  Duplicates are removed by a content hash of
the messages so a view that repeats a sibling is dropped.  Roots, not views,
define the split: a root's views never cross train and bank.

Legacy roots come from the shipped 102-root pool, so the legacy families
stay comparable with the earlier study; the dev and held-out banks for those
families are the shipped blind banks.  The three new families get fresh
roots from fixed seeds.
"""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import families as legacy  # noqa: E402
import new_families as nf  # noqa: E402
import registry as reg  # noqa: E402

V1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))),
                   "paper_cors_v1", "python", "data")
if not os.path.isdir(V1):
    V1 = r"E:\pyproject\rldata\paper_cors_v1\python\data"


def content_hash(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def structure_hash(family, x):
    return hashlib.sha256((family + json.dumps(x, sort_keys=True)).encode("utf-8")).hexdigest()


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def legacy_roots(ref_pool, per_family):
    """Unique identity instances per legacy family from a shipped pool."""
    roots = defaultdict(list)
    seen = defaultdict(set)
    for rec in load_jsonl(ref_pool):
        fam = rec["family"]
        if rec.get("kind") != "identity" or len(roots[fam]) >= per_family:
            continue
        x = legacy.parse_instance(rec["messages"])
        key = json.dumps(x, sort_keys=True)
        if key in seen[fam]:
            continue
        seen[fam].add(key)
        roots[fam].append(x)
    return roots


def write_record(out, family, root_id, view_type, operator, x_par, y, trace_par,
                 trace_y, answer_change_type, split, seed, invariant_rows=None):
    msgs = reg.messages_for(family, y, TEMPLATES)
    changed = reg.trace_diff(trace_par, trace_y)
    if trace_par["answer"] == trace_y["answer"]:
        answer_change_type = "same"
    elif view_type in ("canonical", "symmetry"):
        answer_change_type = "action"
    else:
        answer_change_type = "change"
    rec = {
        "environment": family,
        "family": family,
        "family_id": family.split("_")[0],
        "root_id": root_id,
        "instance_id": f"{root_id}/{view_type}/{operator.get('type', 'id')}/{seed}",
        "parent_id": root_id,
        "split": split,
        "view_type": view_type,
        "operator": operator,
        "difficulty": reg.difficulty(family, x_par),
        "semantic_fields": sorted(x_par.keys()),
        "canonical_input": x_par,
        "edited_input": y,
        "canonical_answer": trace_par["answer"],
        "edited_answer": trace_y["answer"],
        "canonical_trace": trace_par["work"],
        "edited_trace": trace_y["work"],
        "aligned_state_ids": list(range(min(len(trace_par["work"]), len(trace_y["work"])))),
        "changed_state_mask": changed,
        "dependency_mask": changed if answer_change_type == "change" else [],
        "answer_change_type": answer_change_type,
        "solver_verified": True,
        "solver_calls": 2,
        "generation_seed": seed,
        "prompt_tokens": None,
        "target_tokens": None,
        "content_hash": content_hash(msgs),
        "canonical_structure_hash": structure_hash(family, x_par),
        "messages": msgs,
        "target_text": reg.target_text(trace_y),
    }
    if invariant_rows:
        rec["invariant_rows"] = list(invariant_rows)
    out.append(rec)


def build_train(families, roots_per_family, views, seed, out_path, stats):
    rng = random.Random(seed)
    recs = []
    seen = set()
    for family in families:
        if family in reg.LEGACY:
            pool = legacy_roots(os.path.join(V1, "pools", "cors_pool_s17.jsonl"),
                               roots_per_family)
            xs = pool.get(family, [])
        else:
            xs = [nf.sample(family, rng) for _ in range(roots_per_family)]
        for k, x in enumerate(xs[:roots_per_family]):
            root_id = f"{family.split('_')[0]}_r{k:03d}"
            base = reg.solve(family, x)
            write_record(recs, family, root_id, "canonical", {"type": "identity"},
                         x, x, base, base, "same", "train", seed)
            for j in range(views["symmetry"]):
                y, meta = reg.symmetry(family, x, rng, j)
                write_record(recs, family, root_id, "symmetry", meta, x, y,
                             base, reg.solve(family, y), "same", "train", seed)
            for j in range(views["counterfactual"]):
                y, meta = reg.counterfactual(family, x, rng, j)
                write_record(recs, family, root_id, "counterfactual", meta, x, y,
                             base, reg.solve(family, y), "change", "train", seed)
            for j in range(views["neutral"]):
                y, meta = reg.neutral(family, x, rng, j)
                if y is None:
                    y, meta = reg.symmetry(family, x, rng, 90 + j)
                write_record(recs, family, root_id, "neutral", meta, x, y,
                             base, reg.solve(family, y), "same", "train", seed)
            for j in range(views["compositional"]):
                y, meta = reg.counterfactual2(family, x, rng, j)
                write_record(recs, family, root_id, "compositional", meta, x, y,
                             base, reg.solve(family, y), "change", "train", seed)
    keep = []
    for r in recs:
        if r["content_hash"] in seen:
            stats["dropped_duplicates"] += 1
            continue
        seen.add(r["content_hash"])
        keep.append(r)
    rng.shuffle(keep)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["train_records"] = len(keep)
    stats["train_by_view"] = dict(Counter(r["view_type"] for r in keep))
    stats["train_by_family"] = dict(Counter(r["family"] for r in keep))


def bp_legacy_bank_roots(family, k):
    """Dev roots for the extra banks: the disjoint natural dev pool."""
    out = []
    path = os.path.join(os.path.dirname(HERE), "..", "data", "banks", "nat_legacy.jsonl")
    if not os.path.exists(path):
        return []
    for line in load_jsonl(path):
        if line["family"] != family or len(out) >= k:
            continue
        c = [m["content"] for m in line["messages"]][-1]
        try:
            out.append(json.loads(c[c.rfind("INSTANCE: ") + len("INSTANCE: "):]))
        except Exception:
            continue
    return out


def build_extra_bank(family, xs, seed, split, out_path, kind, n_edits=2):
    rng = random.Random(seed)
    out = []
    for k, x in enumerate(xs):
        root_id = f"{family.split('_')[0]}_{split}_{kind}_r{k:03d}"
        base = reg.solve(family, x)
        for j in range(n_edits):
            if kind == "sym":
                y, meta = reg.symmetry(family, x, rng, j)
                gold, pt = reg.solve(family, y)["answer"], base["answer"]
            else:
                y, meta = reg.neutral(family, x, rng, j)
                if y is None:
                    y, meta = reg.symmetry(family, x, rng, 50 + j)
                gold, pt = base["answer"], base["answer"]
            msgs = reg.messages_for(family, y, TEMPLATES)
            out.append({"family": family, "root_id": root_id,
                        "record_id": f"{root_id}/e{j}", "parent_record_id": root_id,
                        "split": split, "view_type": ("symmetry" if kind == "sym" else "neutral"),
                        "edit_type": meta.get("type"), "messages": msgs,
                        "gold": gold, "parent_answer": pt})
    rng.shuffle(out)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))

    return len(out)


def build_bank(family, xs, seed, split, out_path, edits_single=2, edits_two=1):
    rng = random.Random(seed)
    out = []
    for k, x in enumerate(xs):
        root_id = f"{family.split('_')[0]}_{split}_r{k:03d}"
        base = reg.solve(family, x)
        for j in range(edits_single):
            y, meta = reg.counterfactual(family, x, rng, j)
            msgs = reg.messages_for(family, y, TEMPLATES)
            out.append({"family": family, "root_id": root_id,
                        "record_id": f"{root_id}/cf{j}",
                        "parent_record_id": root_id, "split": split,
                        "view_type": "counterfactual", "edit_type": meta.get("type"),
                        "messages": msgs, "gold": reg.solve(family, y)["answer"],
                        "parent_answer": base["answer"], "parent_instance": x,
                        "edited_instance": y})
        for j in range(edits_two):
            y, meta = reg.counterfactual2(family, x, rng, j)
            msgs = reg.messages_for(family, y, TEMPLATES)
            out.append({"family": family, "root_id": root_id,
                        "record_id": f"{root_id}/cf2_{j}",
                        "parent_record_id": root_id, "split": split,
                        "view_type": "compositional", "edit_type": meta.get("type"),
                        "messages": msgs, "gold": reg.solve(family, y)["answer"],
                        "parent_answer": base["answer"], "parent_instance": x,
                        "edited_instance": y})
    rng.shuffle(out)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "..", "data"))
    ap.add_argument("--roots", type=int, default=34)
    ap.add_argument("--bank-roots", type=int, default=12)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--symmetry", type=int, default=3)
    ap.add_argument("--counterfactual", type=int, default=2)
    ap.add_argument("--neutral", type=int, default=1)
    ap.add_argument("--compositional", type=int, default=1)
    ap.add_argument("--skip-legacy", action="store_true")
    args = ap.parse_args()

    global TEMPLATES
    refs = [os.path.join(V1, "pools", "cors_pool_s17.jsonl"),
            os.path.join(V1, "cf_dev", "roots.blind.jsonl")]
    TEMPLATES = reg.load_legacy_templates([p for p in refs if os.path.exists(p)])
    missing = [f for f in reg.LEGACY if f not in TEMPLATES]
    if missing and not args.skip_legacy:
        print("missing legacy templates for", missing)
        return 2

    families = list(reg.ALL)
    if args.skip_legacy:
        families = list(reg.NEW)
    out_root = os.path.abspath(args.out)
    os.makedirs(os.path.join(out_root, "train"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "banks"), exist_ok=True)

    stats = {"dropped_duplicates": 0}
    views = {"symmetry": args.symmetry, "counterfactual": args.counterfactual,
             "neutral": args.neutral, "compositional": args.compositional}
    build_train(families, args.roots, views, args.seed,
                os.path.join(out_root, "train", "pool.jsonl"), stats)

    rng = random.Random(args.seed + 1)
    shipped = {"dev": os.path.join(V1, "cf_dev", "roots.blind.jsonl"),
               "heldout": os.path.join(V1, "cf_heldout", "roots.blind.jsonl"),
               "dev_two": os.path.join(V1, "vista_v1", "cf2_dev", "roots.blind.jsonl")}
    for split in ("dev", "heldout"):
        for family in families:
            short = family.split("_")[0]
            dst = os.path.join(out_root, "banks", f"{split}_{short}.jsonl")
            if family in reg.LEGACY:
                src = shipped.get(split)
                rows = [r for r in load_jsonl(src) if r["family"] == family] if src and os.path.exists(src) else []
                ldir = os.path.dirname(src) if src else V1
                labels, parents = {}, {}
                lp = os.path.join(ldir, "roots.labels.jsonl")
                pp = os.path.join(ldir, "parents.labels.jsonl")
                if os.path.exists(lp):
                    labels = {d["record_id"]: d["answer"] for d in load_jsonl(lp)}
                if os.path.exists(pp):
                    parents = {d["record_id"]: d["answer"] for d in load_jsonl(pp)}
                with open(dst, "w", encoding="utf-8") as f:
                    for r in rows:
                        r.setdefault("split", split)
                        r.setdefault("view_type", "counterfactual")
                        r["gold"] = labels.get(r["record_id"], r.get("gold"))
                        r["parent_answer"] = parents.get(r.get("parent_record_id"),
                                                        r.get("parent_answer"))
                        r["edit_type"] = r.get("cf_meta", {}).get("type")
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                stats[f"{split}_{short}"] = len(rows)
                continue
            xs = [nf.sample(family, rng) for _ in range(args.bank_roots)]
            n = build_bank(family, xs, args.seed + (7 if split == "dev" else 9),
                           split, dst)
            stats[f"{split}_{short}"] = n
    for family in families:
        short = family.split("_")[0]
        src = shipped["dev_two"]
        if family in reg.LEGACY and os.path.exists(src):
            rows = [r for r in load_jsonl(src) if r["family"] == family]
            dst = os.path.join(out_root, "banks", f"dev_two_{short}.jsonl")
            with open(dst, "w", encoding="utf-8") as f:
                for r in rows:
                    r.setdefault("split", "dev")
                    r.setdefault("view_type", "compositional")
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            stats[f"dev_two_{short}"] = len(rows)
        elif family in reg.LEGACY:
            stats[f"dev_two_{short}"] = 0
        else:
            xs = [nf.sample(family, rng) for _ in range(args.bank_roots)]
            n = build_bank(family, xs, args.seed + 11, "dev",
                           os.path.join(out_root, "banks", f"dev_two_{short}.jsonl"),
                           edits_single=0, edits_two=2)
            stats[f"dev_two_{short}"] = n

    rng2 = random.Random(args.seed + 13)
    for family in families:
        short = family.split("_")[0]
        xs = [nf.sample(family, rng2) for _ in range(args.bank_roots)] if family in reg.NEW else              bp_legacy_bank_roots(family, args.bank_roots)
        for kind in ("sym", "neu"):
            n = build_extra_bank(family, xs, args.seed + 21, "dev",
                                 os.path.join(out_root, "banks", f"dev_{kind}_{short}.jsonl"), kind)
            stats[f"dev_{kind}_{short}"] = n

    man = {"seed": args.seed, "roots_per_family": args.roots,
           "views": views, "families": families, "stats": stats,
           "v1_data": V1}
    with open(os.path.join(out_root, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("wrote", out_root)


if __name__ == "__main__":
    main()
