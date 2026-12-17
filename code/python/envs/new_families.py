"""Three dependency-structured families with exact solvers and certified edits.

Each family exposes the same five entry points as families.py so the pool
builder can treat all six families uniformly:

  solve(x)                    -> {"work": rows, "answer": a}
  symmetry_view(x, rng, j)    -> (y, meta), answer preserved
  counterfactual(x, rng, j)   -> (y, meta), answer certified different
  neutral_edit(x, rng, j)     -> (y, meta), answer certified equal
  counterfactual2(x, rng, j)  -> (y, meta), two fields, answer different

Subset Sum encodes the reachable-sum set as one integer bitmask per row, so
the trace is a genuine dependency chain (row i depends on row i-1 and a_i)
and the state is exactly verifiable.  Shortest Path uses Bellman-Ford rounds
over a distance vector.  Edit Distance prints the DP rows.
"""
INF = 10 ** 9
SS = "ss_Subset Sum"
SP = "sp_Shortest Path"
ED = "ed_Edit Distance"


def ss_trace(x):
    mask = 1
    work = [[0, mask]]
    cap = (1 << (x["t"] + 1)) - 1
    for i, a in enumerate(x["a"], 1):
        mask = (mask | (mask << a)) & cap
        work.append([i, mask])
    return {"work": work, "answer": int((mask >> x["t"]) & 1)}


def sp_trace(x):
    n, src = x["n"], 0
    dist = [INF] * n
    dist[src] = 0
    work = [[0, list(dist)]]
    for r in range(1, n):
        prev = list(dist)
        for (u, v, w) in x["edges"]:
            if prev[u] + w < dist[v]:
                dist[v] = prev[u] + w
            if prev[v] + w < dist[u]:
                dist[u] = prev[v] + w
        work.append([r, list(dist)])
    ans = dist[x["t"]]
    return {"work": work, "answer": ans if ans < INF else -1}


def ed_trace(x):
    s, t = x["s"], x["t"]
    prev = list(range(len(t) + 1))
    work = [[0, list(prev)]]
    for i in range(1, len(s) + 1):
        cur = [i] + [0] * len(t)
        for j in range(1, len(t) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                          prev[j - 1] + (s[i - 1] != t[j - 1]))
        work.append([i, list(cur)])
        prev = cur
    return {"work": work, "answer": prev[-1]}


def ss_brute(x):
    for bits in range(1 << len(x["a"])):
        tot = 0
        for i in range(len(x["a"])):
            if (bits >> i) & 1:
                tot += x["a"][i]
        if tot == x["t"]:
            return 1
    return 0


def sp_brute(x):
    n, t = x["n"], x["t"]
    best = {0: 0}
    for _ in range(n - 1):
        upd = dict(best)
        for u, du in best.items():
            for (a, b, w) in x["edges"]:
                v = b if a == u else (a if b == u else None)
                if v is not None and du + w < upd.get(v, INF):
                    upd[v] = du + w
        best = upd
    return best.get(t, -1)


def _ss_symmetry(x, rng, j):
    a = list(x["a"])
    rng.shuffle(a)
    if len(a) > 1 and a == x["a"]:
        a[0], a[1] = a[1], a[0]
    return {"t": x["t"], "a": a}, {"type": "perm"}


def _sp_symmetry(x, rng, j):
    n = x["n"]
    inner = list(range(1, n))
    rng.shuffle(inner)
    fwd = {0: 0}
    for i, lab in enumerate(inner, 1):
        fwd[i] = lab
    if all(fwd[i] == i for i in fwd) and n > 2:
        a, b = rng.sample([i for i in range(1, n)], 2)
        fwd[a], fwd[b] = fwd[b], fwd[a]
    edges = [(fwd[u], fwd[v], w) for (u, v, w) in x["edges"]]
    return {"n": n, "t": fwd[x["t"]], "edges": edges}, {"type": "relabel", "fwd": fwd}


def _ed_symmetry(x, rng, j):
    return {"s": x["s"][::-1], "t": x["t"][::-1]}, {"type": "reverse"}


def _ss_counterfactual(x, rng, j):
    base = ss_trace(x)["answer"]
    cands = [x["t"] + 1, x["t"] - 1, x["t"] + 7, x["t"] - 4,
             x["a"][0], 2 * x["a"][0], sum(x["a"]) + 1, sum(x["a"]) + 2]
    cands += [rng.randint(1, max(2, 2 * sum(x["a"]))) for _ in range(64)]
    for t in cands:
        if t < 1 or t == x["t"]:
            continue
        y = {"t": t, "a": list(x["a"])}
        if ss_trace(y)["answer"] != base:
            return y, {"type": "target_edit", "target": t}
    raise RuntimeError("ss: no counterfactual")


def _sp_counterfactual(x, rng, j):
    base = sp_trace(x)["answer"]
    for _ in range(64):
        edges = list(x["edges"])
        i = rng.randrange(len(edges))
        u, v, w = edges[i]
        edges[i] = (u, v, max(1, w + rng.choice([-4, -3, -2, -1, 1, 2, 3, 4])))
        y = {"n": x["n"], "t": x["t"], "edges": edges}
        if sp_trace(y)["answer"] != base:
            return y, {"type": "edge_weight", "index": i}
    raise RuntimeError("sp: no counterfactual")


def _ed_counterfactual(x, rng, j):
    base = ed_trace(x)["answer"]
    for _ in range(64):
        s = list(x["s"])
        i = rng.randrange(len(s))
        s[i] = rng.choice([c for c in "abc" if c != s[i]])
        y = {"s": "".join(s), "t": x["t"]}
        if ed_trace(y)["answer"] != base:
            return y, {"type": "substitute", "index": i}
    raise RuntimeError("ed: no counterfactual")


def _ss_neutral(x, rng, j):
    big = x["t"] + rng.randint(1, 3)
    y = {"t": x["t"], "a": list(x["a"]) + [big]}
    if ss_trace(y)["answer"] == ss_trace(x)["answer"]:
        return y, {"type": "append_oversize", "index": len(x["a"])}
    return None, None


def _sp_neutral(x, rng, j):
    u, v, w = rng.choice(x["edges"])
    edges = list(x["edges"]) + [(u, v, w + rng.randint(1, 5))]
    y = {"n": x["n"], "t": x["t"], "edges": edges}
    if sp_trace(y)["answer"] == sp_trace(x)["answer"]:
        return y, {"type": "parallel_edge", "index": len(x["edges"])}
    return None, None


def _ed_neutral(x, rng, j):
    base = ed_trace(x)["answer"]
    for _ in range(64):
        s = list(x["s"])
        i = rng.randrange(len(s))
        s[i] = rng.choice([c for c in "abc" if c != s[i]])
        y = {"s": "".join(s), "t": x["t"]}
        if ed_trace(y)["answer"] == base:
            return y, {"type": "substitute_preserving", "index": i}
    return None, None


def _ss_counterfactual2(x, rng, j):
    base = ss_trace(x)["answer"]
    total = sum(x["a"])
    cands = [x["t"] + 1, x["t"] - 1, x["t"] + 2, total + 1, total + 3,
             x["a"][0], x["a"][0] + x["a"][-1]]
    cands += [rng.randint(1, max(2, total + 4)) for _ in range(64)]
    for t in cands:
        if t < 1 or t == x["t"]:
            continue
        for _ in range(8):
            a = list(x["a"])
            i = rng.randrange(len(a))
            a[i] = max(1, a[i] + rng.choice([-2, -1, 1, 2]))
            y = {"t": t, "a": a}
            if ss_trace(y)["answer"] != base:
                return y, {"type": "two_field", "target": t, "index": i}
    raise RuntimeError("ss: no two-field counterfactual")


def _sp_counterfactual2(x, rng, j):
    base = sp_trace(x)["answer"]
    for _ in range(96):
        edges = list(x["edges"])
        i, k = rng.sample(range(len(edges)), 2)
        for p in (i, k):
            u, v, w = edges[p]
            edges[p] = (u, v, max(1, w + rng.choice([-3, -2, -1, 1, 2, 3])))
        y = {"n": x["n"], "t": x["t"], "edges": edges}
        if sp_trace(y)["answer"] != base:
            return y, {"type": "two_field", "index": [i, k]}
    raise RuntimeError("sp: no two-field counterfactual")


def _ed_counterfactual2(x, rng, j):
    base = ed_trace(x)["answer"]
    for _ in range(96):
        s = list(x["s"])
        i, k = rng.sample(range(len(s)), 2)
        for p in (i, k):
            s[p] = rng.choice([c for c in "abc" if c != s[p]])
        y = {"s": "".join(s), "t": x["t"]}
        if ed_trace(y)["answer"] != base:
            return y, {"type": "two_field", "index": [i, k]}
    raise RuntimeError("ed: no two-field counterfactual")


SOLVERS = {SS: ss_trace, SP: sp_trace, ED: ed_trace}
BRUTE = {SS: ss_brute, SP: sp_brute}
SYMMETRY = {SS: _ss_symmetry, SP: _sp_symmetry, ED: _ed_symmetry}
CF = {SS: _ss_counterfactual, SP: _sp_counterfactual, ED: _ed_counterfactual}
NEUTRAL = {SS: _ss_neutral, SP: _sp_neutral, ED: _ed_neutral}
CF2 = {SS: _ss_counterfactual2, SP: _sp_counterfactual2, ED: _ed_counterfactual2}
FAMILIES = [SS, SP, ED]


def sample(family, rng, n_items=None):
    if family == SS:
        n = n_items or rng.randint(3, 6)
        a = [rng.randint(1, 9) for _ in range(n)]
        pick = [i for i in range(n) if rng.random() < 0.5] or [0]
        t = sum(a[i] for i in pick)
        return {"t": t, "a": a}
    if family == SP:
        n = n_items or rng.randint(4, 6)
        edges = []
        for v in range(1, n):
            u = rng.randrange(v)
            w = rng.randint(1, 9)
            edges.append((u, v, w))
        extra = rng.randint(0, 2)
        for _ in range(extra):
            u, v = rng.sample(range(n), 2)
            if u > v:
                u, v = v, u
            w = rng.randint(1, 9)
            edges.append((u, v, w))
        return {"n": n, "t": n - 1, "edges": edges}
    if family == ED:
        n1 = rng.randint(4, 7)
        n2 = rng.randint(4, 7)
        s = "".join(rng.choice("abc") for _ in range(n1))
        t = "".join(rng.choice("abc") for _ in range(n2))
        return {"s": s, "t": t}
    raise ValueError(family)
