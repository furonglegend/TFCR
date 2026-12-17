"""Counterfactual interventions and orbit views for the three constructive families.

Every intervention changes the instance minimally and recomputes the trace and
answer with an independent solver. Symmetry views keep the canonical answer
recoverable through an inverse answer action. All randomness is seeded per root
so datasets are reproducible.
"""
import json
import random

GIFT = "1399_B. Gifts Fixing"
APPLE = "632_A. Grandma Laura and Apples"
SOCIAL = "1234_B2. Social Network (hard version)"
AB = "ab. A::B rewriting"


def ab_steps(tokens, max_steps=80):
    """Rewrite an A::B program.  Returns the list of programs, or None when the
    program does not halt within max_steps or loops."""
    steps = [list(tokens)]
    seen = {tuple(tokens)}
    for _ in range(max_steps):
        cur = steps[-1]
        nxt = None
        for i in range(len(cur) - 1):
            a, b = cur[i], cur[i + 1]
            if a == "A#" and b == "#A":
                nxt = cur[:i] + cur[i + 2:]
            elif a == "A#" and b == "#B":
                nxt = cur[:i] + ["#B", "A#"] + cur[i + 2:]
            elif a == "B#" and b == "#A":
                nxt = cur[:i] + ["#A", "B#"] + cur[i + 2:]
            elif a == "B#" and b == "#B":
                nxt = cur[:i] + cur[i + 2:]
            if nxt is not None:
                break
        if nxt is None:
            return steps
        if tuple(nxt) in seen:
            return None
        steps.append(nxt)
        seen.add(tuple(nxt))
    return None


def ab_trace(x):
    steps = ab_steps(x["tokens"])
    work = [[k, " ".join(p)] for k, p in enumerate(steps)]
    return {"work": work, "answer": " ".join(steps[-1])}


def ab_swap_answer(ans):
    return ans.translate(str.maketrans("AB", "BA"))


def ab_swap_tokens(tokens):
    m = {"A#": "B#", "B#": "A#", "#A": "#B", "#B": "#A"}
    return [m[t] for t in tokens]


def gift_trace(x):
    ma, mb = min(x["a"]), min(x["b"])
    work = [[ma, mb, 0]]
    total = 0
    for i, (a, b) in enumerate(zip(x["a"], x["b"])):
        da, db = a - ma, b - mb
        move = max(da, db)
        total += move
        work.append([i, da, db, move, total])
    return {"work": work, "answer": total}


def apple_trace(x):
    work = [[0, 0]]
    stock = total = 0
    for i in range(x["n"]):
        pos = x["n"] - 1 - i
        bit = int(x["buyers"][pos] == "halfplus")
        double = 2 * stock
        stock = double + bit
        charge = stock * (x["p"] // 2)
        total += charge
        work.append([pos, bit, double, stock, charge, total])
    return {"work": work, "answer": total}


def social_trace(x):
    q = []
    work = [[[]]]
    for i, v in enumerate(x["ids"]):
        present = v in q
        resident = q.index(v) if present else -1
        evicted = None
        if not present:
            if len(q) == x["k"]:
                evicted = q.pop()
            q.insert(0, v)
        work.append([i, present, resident, evicted, list(q)])
    return {"work": work, "answer": [len(q), *q]}


SOLVERS = {GIFT: gift_trace, APPLE: apple_trace, SOCIAL: social_trace, AB: ab_trace}


def solve(family, x):
    return SOLVERS[family](x)


def symmetry_view(family, x, rng, j):
    """Answer-preserving group element (or element composed with translation)."""
    if family == GIFT:
        n = x["n"]
        perm = list(range(n))
        rng.shuffle(perm)
        if n > 1 and perm == list(range(n)):
            perm[0], perm[1] = perm[1], perm[0]
        y = dict(x)
        y["a"] = [x["a"][i] for i in perm]
        y["b"] = [x["b"][i] for i in perm]
        if j % 2 == 1:
            high = max(max(y["a"]), max(y["b"]))
            delta = rng.randint(1, min(5000, 10**9 - high))
            y["a"] = [v + delta for v in y["a"]]
            y["b"] = [v + delta for v in y["b"]]
        return y, {"type": "perm_shift"}
    if family == APPLE:
        scale = [2, 3, 4, 5, 6, 8, 10][j % 7]
        y = dict(x)
        y["p"] = x["p"] * scale
        return y, {"type": "scale", "s": scale}
    if family == AB:
        y = dict(x)
        y["tokens"] = ab_swap_tokens(x["tokens"])
        return y, {"type": "ab_swap"}
    if family == SOCIAL:
        uniq = list(dict.fromkeys(x["ids"]))
        labels = uniq[:]
        rng.shuffle(labels)
        fwd = dict(zip(uniq, labels))
        if len(uniq) > 1 and all(fwd[v] == v for v in uniq):
            a, b = rng.sample(uniq, 2)
            fwd[a], fwd[b] = fwd[b], fwd[a]
        y = dict(x)
        y["ids"] = [fwd[v] for v in x["ids"]]
        return y, {"type": "rename", "fwd": fwd}
    raise ValueError(family)


def counterfactual(family, x, rng, j):
    """Minimal semantic intervention. Returns (new instance, meta) with the
    guarantee that the recomputed answer differs from the original answer."""
    base_ans = solve(family, x)["answer"]
    for _ in range(24):
        if family == GIFT:
            y = {"n": x["n"], "a": list(x["a"]), "b": list(x["b"])}
            i = rng.randrange(x["n"])
            arr = "a" if rng.random() < 0.5 else "b"
            step = rng.choice([1, 2, 3, 5, 8, 13])
            if rng.random() < 0.5:
                y[arr][i] = x[arr][i] + step
            else:
                y[arr][i] = max(1, x[arr][i] - step)
            meta = {"type": "value_edit", "index": i, "array": arr}
        elif family == APPLE:
            y = {"n": x["n"], "p": x["p"], "buyers": list(x["buyers"])}
            # flip a non-final buyer; final buyer must stay halfplus
            i = rng.randrange(x["n"] - 1)
            y["buyers"][i] = "half" if x["buyers"][i] == "halfplus" else "halfplus"
            meta = {"type": "buyer_flip", "index": i}
        elif family == SOCIAL:
            y = {"n": x["n"], "k": x["k"], "ids": list(x["ids"])}
            mode = rng.random()
            if mode < 0.4 and x["k"] > 1:
                # capacity intervention: always changes the queue process
                y["k"] = x["k"] - 1 if rng.random() < 0.5 else x["k"] + 1
                meta = {"type": "capacity_edit", "k": y["k"]}
            else:
                i = rng.randrange(len(x["ids"]))
                if mode < 0.7:
                    pool = [v for v in set(x["ids"]) if v != x["ids"][i]]
                    y["ids"][i] = rng.choice(pool) if pool else x["ids"][i] + 1000
                else:
                    y["ids"][i] = max(x["ids"]) + rng.randint(1, 50)
                meta = {"type": "id_edit", "index": i}
        elif family == AB:
            y = {"tokens": list(x["tokens"])}
            i = rng.randrange(len(x["tokens"]))
            choices = [t for t in ["A#", "B#", "#A", "#B"] if t != x["tokens"][i]]
            y["tokens"][i] = rng.choice(choices)
            meta = {"type": "token_edit", "index": i}
        else:
            raise ValueError(family)
        if family == AB and ab_steps(y["tokens"]) is None:
            continue
        new_ans = solve(family, y)["answer"]
        if new_ans != base_ans:
            return y, meta
    raise RuntimeError("no answer-changing intervention found")


def neutral_edit(family, x, rng, j):
    """Semantic edit that the solver certifies as answer preserving, where the
    edit is not a group element of the symmetry view.  Returns (y, meta) or
    (None, None) when the family has no such edit at hand."""
    base = solve(family, x)["answer"]
    for _ in range(32):
        if family == GIFT:
            ma, mb = min(x["a"]), min(x["b"])
            i = rng.randrange(x["n"])
            da, db = x["a"][i] - ma, x["b"][i] - mb
            y = {"n": x["n"], "a": list(x["a"]), "b": list(x["b"])}
            if da < db:
                y["a"][i] = x["a"][i] + rng.randint(1, db - da)
            elif db < da:
                y["b"][i] = x["b"][i] + rng.randint(1, da - db)
            else:
                continue
            meta = {"type": "excess_preserving", "index": i}
        elif family == SOCIAL:
            q = base[1:]
            if not q:
                continue
            v = rng.choice(q)
            y = {"n": x["n"] + 1, "k": x["k"], "ids": list(x["ids"]) + [v]}
            meta = {"type": "resident_append", "index": len(x["ids"])}
        elif family == AB:
            y = {"tokens": list(x["tokens"])}
            i = rng.randrange(len(x["tokens"]))
            choices = [t for t in ["A#", "B#", "#A", "#B"] if t != x["tokens"][i]]
            y["tokens"][i] = rng.choice(choices)
            meta = {"type": "token_edit", "index": i}
        else:
            return None, None
        if family == AB and ab_steps(y["tokens"]) is None:
            continue
        if solve(family, y)["answer"] == base:
            return y, meta
    return None, None


def counterfactual2(family, x, rng, j):
    """Two-field intervention.  Both fields change and the solver certifies an
    answer change with respect to the root."""
    base = solve(family, x)["answer"]
    for _ in range(64):
        if family == GIFT:
            y = {"n": x["n"], "a": list(x["a"]), "b": list(x["b"])}
            i, k = rng.sample(range(x["n"]), 2)
            ai = "a" if rng.random() < 0.5 else "b"
            bk = "a" if rng.random() < 0.5 else "b"
            y[ai][i] = max(1, x[ai][i] + rng.choice([-13, -8, -3, -1, 1, 2, 5]))
            y[bk][k] = max(1, x[bk][k] + rng.choice([-13, -8, -3, -1, 1, 2, 5]))
            meta = {"type": "two_field", "index": [i, k], "array": [ai, bk]}
        elif family == APPLE:
            y = {"n": x["n"], "p": x["p"], "buyers": list(x["buyers"])}
            i, k = rng.sample(range(x["n"] - 1), 2)
            for p in (i, k):
                y["buyers"][p] = "half" if x["buyers"][p] == "halfplus" else "halfplus"
            meta = {"type": "two_field", "index": [i, k]}
        elif family == SOCIAL:
            y = {"n": x["n"], "k": x["k"], "ids": list(x["ids"])}
            i, k = rng.sample(range(len(x["ids"])), 2)
            hi = max(x["ids"]) + rng.randint(1, 50)
            y["ids"][i] = hi
            y["ids"][k] = hi + rng.randint(1, 50)
            meta = {"type": "two_field", "index": [i, k]}
        elif family == AB:
            y = {"tokens": list(x["tokens"])}
            i, k = rng.sample(range(len(x["tokens"])), 2)
            for p in (i, k):
                choices = [t for t in ["A#", "B#", "#A", "#B"] if t != x["tokens"][p]]
                y["tokens"][p] = rng.choice(choices)
            meta = {"type": "two_field", "index": [i, k]}
        else:
            raise ValueError(family)
        if family == AB and ab_steps(y["tokens"]) is None:
            continue
        if solve(family, y)["answer"] != base:
            return y, meta
    raise RuntimeError("no two-field intervention found")


def trace_diff_rows(parent_trace, edited_trace):
    """Row indices whose serialized content differs between two traces."""
    a = [json.dumps(r, separators=(",", ":")) for r in parent_trace["work"]]
    b = [json.dumps(r, separators=(",", ":")) for r in edited_trace["work"]]
    if len(a) != len(b):
        return list(range(min(len(a), len(b))))
    return [i for i, (u, v) in enumerate(zip(a, b)) if u != v]


def build_root_variants(family, x, n_sym, n_cf, seed,
                        n_neutral=0, n_cf2=0, mask_cf=True):
    """Return list of variant dicts for one root.

    Views are identity, symmetry, answer-changing single-field edits, answer
    preserving semantic edits, and two-field edits.  Counterfactual and
    two-field views carry changed_rows, the trace rows that differ from the
    parent trace, for state-targeted token weighting.
    """
    rng = random.Random(seed)
    out = []
    base = solve(family, x)

    def add(kind, y, meta, need_change=None, mask=False):
        t = solve(family, y)
        if need_change is True:
            assert t["answer"] != base["answer"]
        if need_change is False:
            assert t["answer"] == base["answer"]
        rec = {"kind": kind, "instance": y, "trace": t,
               "answer": t["answer"], "meta": meta}
        rec["changed_rows"] = trace_diff_rows(base, t) if mask else None
        out.append(rec)

    add("identity", x, {"type": "identity"})
    for j in range(n_sym):
        y, meta = symmetry_view(family, x, rng, j)
        add("symmetry", y, meta)
    for j in range(n_cf):
        y, meta = counterfactual(family, x, rng, j)
        add("counterfactual", y, meta, need_change=True, mask=mask_cf)
    for j in range(n_neutral):
        y, meta = neutral_edit(family, x, rng, j)
        if y is None:
            y, meta = symmetry_view(family, x, rng, n_sym + j)
            add("symmetry", y, meta)
        else:
            add("neutral", y, meta, need_change=False, mask=mask_cf)
    for j in range(n_cf2):
        y, meta = counterfactual2(family, x, rng, j)
        add("counterfactual2", y, meta, need_change=True, mask=mask_cf)
    return out


def parse_instance(messages):
    return json.loads(messages[-1]["content"].split("INSTANCE: ")[-1])


def replace_instance(messages, instance):
    out = [dict(m) for m in messages]
    content = out[-1]["content"]
    prefix = content[:content.rfind("INSTANCE: ") + len("INSTANCE: ")]
    out[-1]["content"] = prefix + json.dumps(instance, separators=(",", ":"), sort_keys=True)
    return out


if __name__ == "__main__":
    # unit tests: identity action, inverse recovery, CF answer change
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(0)
    gx = {"n": 6, "a": [rng.randint(1, 50) for _ in range(6)],
          "b": [rng.randint(1, 50) for _ in range(6)]}
    ax = {"n": 6, "p": 12, "buyers": ["half", "halfplus", "half", "halfplus", "half", "halfplus"]}
    sx = {"n": 8, "k": 3, "ids": [1, 2, 3, 1, 4, 2, 5, 3]}
    for fam, x in [(GIFT, gx), (APPLE, ax), (SOCIAL, sx)]:
        base = solve(fam, x)["answer"]
        for j in range(200):
            y, meta = symmetry_view(fam, x, rng, j)
            ans = solve(fam, y)["answer"]
            if fam == GIFT:
                assert ans == base
            elif fam == APPLE:
                assert ans == base * meta["s"]
            else:
                inv = {v: k for k, v in meta["fwd"].items()}
                rec = [ans[0]] + [inv.get(v, v) for v in ans[1:]]
                assert rec == base
            yc, mc = counterfactual(fam, x, rng, j)
            assert solve(fam, yc)["answer"] != base
        print(fam, "200 symmetry + 200 counterfactual checks OK")