"""Gate 0: solver correctness, edit certificates and determinism for six families.

Checks, per family: the solver agrees with an independent brute force where
one exists, a symmetry view preserves the answer, a counterfactual view
changes it, a neutral view preserves it, two runs with the same seed give
byte identical records, and every pooled record's changed_state_mask equals
the row diff recomputed from its two traces.
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.path.join(os.path.dirname(HERE), "envs")
sys.path.insert(0, ENV)

import build_pools as bp  # noqa: E402
import families as legacy  # noqa: E402
import new_families as nf  # noqa: E402
import registry as reg  # noqa: E402

V1 = bp.V1
TEMPLATES = reg.load_legacy_templates([os.path.join(V1, "pools", "cors_pool_s17.jsonl")])


def sym_answer_ok(family, base, got, meta):
    """Symmetry may move the answer through a known inverse action."""
    if family == legacy.APPLE:
        return got == base * meta["s"]
    if family == legacy.SOCIAL:
        inv = {v: k for k, v in meta["fwd"].items()}
        return [got[0]] + [inv.get(v, v) for v in got[1:]] == list(base)
    return got == base


def one_family(family, n=200, seed=0):
    rng = random.Random(seed)
    if family in reg.LEGACY:
        xs = bp.legacy_roots(os.path.join(V1, "pools", "cors_pool_s17.jsonl"), n).get(family, [])
        reps = n // max(1, len(xs)) + 1
        xs = (xs * reps)[:n] if xs else []
    else:
        xs = [nf.sample(family, rng) for _ in range(n)]
    assert xs, family
    for k, x in enumerate(xs):
        base = reg.solve(family, x)
        if family in nf.BRUTE:
            assert nf.BRUTE[family](x) == base["answer"], (family, "brute", x)
        y, meta = reg.symmetry(family, x, rng, k)
        got = reg.solve(family, y)["answer"]
        assert sym_answer_ok(family, base["answer"], got, meta), (family, "sym", x)
        yc, _ = reg.counterfactual(family, x, rng, k)
        assert reg.solve(family, yc)["answer"] != base["answer"], (family, "cf", x)
        yn, _ = reg.neutral(family, x, rng, k)
        if yn is not None:
            assert reg.solve(family, yn)["answer"] == base["answer"], (family, "neutral", x)
        y2, _ = reg.counterfactual2(family, x, rng, k)
        assert reg.solve(family, y2)["answer"] != base["answer"], (family, "cf2", x)
    return len(xs)


def determinism(family, seed=17):
    a, b = [], []
    for out in (a, b):
        rng = random.Random(seed)
        for k in range(8):
            x = nf.sample(family, rng) if family in reg.NEW else \
                bp.legacy_roots(os.path.join(V1, "pools", "cors_pool_s17.jsonl"), 8)[family][k]
            for j in range(2):
                y, m = reg.counterfactual(family, x, rng, j)
                out.append(json.dumps([y, reg.solve(family, y)], sort_keys=True))
                out.append(json.dumps(reg.messages_for(family, y, TEMPLATES), sort_keys=True))
    assert a == b, family


def pool_integrity(path):
    if not os.path.exists(path):
        return 0
    n = 0
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        diff = reg.trace_diff({"work": r["canonical_trace"]}, {"work": r["edited_trace"]})
        assert diff == r["changed_state_mask"], (r["root_id"], r["view_type"], diff, r["changed_state_mask"])
        exp = ("same" if r["canonical_answer"] == r["edited_answer"]
               else "action" if r["view_type"] in ("canonical", "symmetry")
               else "change")
        assert r["answer_change_type"] == exp, (r["root_id"], r["view_type"])
        n += 1
    return n


def main():
    total = 0
    for family in reg.ALL:
        total += one_family(family)
        determinism(family)
        print(family, "ok", flush=True)
    pool = os.path.join(os.path.dirname(os.path.dirname(ENV)), "data", "train", "pool.jsonl")
    n = pool_integrity(pool)
    print(f"pool integrity rows={n}")
    print("GATE0 OK families", len(reg.ALL), "instances", total)


if __name__ == "__main__":
    main()
