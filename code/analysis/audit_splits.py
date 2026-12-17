#!/usr/bin/env python3
"""Audit split integrity and duplication across the existing constructive banks.

The reviewer demanded a data-leakage audit: no root may appear in both a
training pool and any evaluation bank, no exact duplicate prompt may appear
twice, and symmetry-orbit duplicates (different roots that are transforms of
each other) must be reported.  This script runs that audit over the shipped
v1 data and over any TRACE-ALLOC JSONL pools and banks, and writes
reports/data_leakage_audit.json.  It only reads files.
"""
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"E:\pyproject\rldata"
V1 = os.path.join(ROOT, "paper_cors_v1", "python", "data")
TA = os.path.join(ROOT, "tracealloc")
OUT = os.path.join(TA, "analysis", "reports")


def root_key(rec):
    for k in ("root_id", "root_index", "lineage_id"):
        if rec.get(k) is not None:
            return str(rec.get(k))
    pid = rec.get("parent_id") or rec.get("parent_record_id")
    if pid is not None:
        return str(pid)
    return str(rec.get("record_id", rec.get("instance_id", "")))


def prompt_hash(rec):
    msgs = rec.get("messages") or []
    blob = json.dumps(msgs, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def structure_key(rec):
    """Coarse structure signature: family plus the multiset of numeric fields.

    Two roots whose signature matches are symmetry-orbit candidates and are
    reported for manual inspection rather than treated as leakage.
    """
    inst = rec.get("instance") or rec.get("canonical_input")
    if inst is None:
        for m in rec.get("messages") or []:
            text = m.get("content") or ""
            i = text.rfind("INSTANCE: ")
            if i >= 0:
                try:
                    inst = json.loads(text[i + len("INSTANCE: "):].strip())
                except Exception:
                    inst = None
                break
    nums = []
    if isinstance(inst, dict):
        for v in inst.values():
            if isinstance(v, int):
                nums.append(v)
            elif isinstance(v, list) and v and all(isinstance(x, int) for x in v):
                nums.extend(sorted(v))
            elif isinstance(v, str):
                nums.extend(sorted(ord(c) for c in v))
    return (rec.get("family", rec.get("env", "")), tuple(sorted(nums)))


def main():
    groups = {}
    for path in sorted(glob.glob(os.path.join(V1, "pools", "*.jsonl"))):
        groups["train:" + os.path.basename(path)] = load(path)
    for path in sorted(glob.glob(os.path.join(V1, "vista_v1", "pools", "*.jsonl"))):
        groups["train:" + os.path.basename(path)] = load(path)
    for bank in ("cf_dev", "cf_heldout"):
        p = os.path.join(V1, bank, "roots.blind.jsonl")
        if os.path.exists(p):
            groups["bank:" + bank] = load(p)
    for bank in ("neutral_dev", "cf2_dev", "sizeood_cf"):
        p = os.path.join(V1, "vista_v1", bank, "roots.blind.jsonl")
        if os.path.exists(p):
            groups["bank:" + bank] = load(p)
    for path in sorted(glob.glob(os.path.join(TA, "data", "**", "*.jsonl"), recursive=True)):
        rel = os.path.relpath(path, os.path.join(TA, "data"))
        groups["tracealloc:" + rel.replace(os.sep, "/")] = load(path)

    report = {"groups": {}, "train_bank_root_overlap": [], "duplicate_prompts": [],
              "structure_collisions": []}
    roots_by_group = {}
    hashes = defaultdict(list)
    structs = defaultdict(list)
    for name, recs in groups.items():
        roots = {root_key(r) for r in recs}
        roots_by_group[name] = roots
        report["groups"][name] = {"records": len(recs), "distinct_roots": len(roots)}
        for r in recs:
            hashes[prompt_hash(r)].append((name, root_key(r)))
            structs[structure_key(r)].append((name, root_key(r)))
    trains = [n for n in groups if n.startswith("train:")]
    banks = [n for n in groups if not n.startswith("train:")]
    for t in trains:
        for b in banks:
            inter = roots_by_group[t] & roots_by_group[b]
            if inter:
                report["train_bank_root_overlap"].append(
                    {"train": t, "bank": b, "n": len(inter), "sample": sorted(inter)[:5]})
    for h, where in hashes.items():
        per_group = defaultdict(list)
        for name, rk in where:
            per_group[name].append(rk)
        for name, rks in per_group.items():
            if len(rks) > 1:
                report["duplicate_prompts"].append(
                    {"kind": "within_group", "hash": h[:12], "group": name,
                     "roots": sorted(set(rks))[:6], "count": len(rks)})
        train_groups = {n for n in per_group if n.startswith("train:")}
        bank_groups = {n for n in per_group if not n.startswith("train:")}
        if train_groups and bank_groups:
            report["duplicate_prompts"].append(
                {"kind": "train_bank", "hash": h[:12],
                 "where": [(n, r) for n, r in where][:6]})
    for key, where in structs.items():
        bases = {w[1].split("/")[0] for w in where}
        if len(bases) > 1 and len(where) <= 8:
            report["structure_collisions"].append(
                {"family": key[0], "signature_len": len(key[1]),
                 "roots": sorted(bases)[:6], "where": where[:6]})
    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, "data_leakage_audit.json")
    json.dump(report, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("groups", len(groups),
          "root_overlap", len(report["train_bank_root_overlap"]),
          "dup_prompts", len(report["duplicate_prompts"]),
          "structure_collisions", len(report["structure_collisions"]))
    print("wrote", dst)


if __name__ == "__main__":
    main()
