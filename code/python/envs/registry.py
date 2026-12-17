"""Unified registry over the six families.

The three legacy families keep the exact prompt template of the shipped pools,
extracted from a reference row, so new pools mix with the old ones without a
format change.  The three new families use the same system instruction and
the same PUBLIC ROW TYPES convention, with their own problem text.

Every family exposes solve, symmetry, counterfactual, neutral and two-field
counterfactual, and this module adds a generic trace diff so changed-state
masks are computed the same way everywhere.
"""
import json

import families as legacy
import new_families as nf

LEGACY = [legacy.GIFT, legacy.APPLE, legacy.SOCIAL]
NEW = list(nf.FAMILIES)
ALL = LEGACY + NEW

NEW_PROMPTS = {
    nf.SS: (
        "Given positive integers a and a target t, decide whether some subset of a sums to t. "
        "Answer is 1 when such a subset exists and 0 otherwise.",
        "PUBLIC ROW TYPES: work[0] is [i:int,mask:int] with i=0 and mask=1, the empty reachable set. "
        "Every later row is [i:int,mask:int] where mask is the integer bitmask of sums reachable using the first i items. "
        "Answer is 0 or 1.",
    ),
    nf.SP: (
        "Given an undirected weighted graph on n nodes with edges [u,v,w] and a target node t, find the length of a shortest path from node 0 to t. "
        "Answer is the distance, or -1 when t is unreachable.",
        "PUBLIC ROW TYPES: every row is [round:int,dist:list[int]] where dist[v] is the current distance from 0 to v after that Bellman-Ford round and unreachable nodes carry 1000000000. "
        "Answer is an integer, -1 when unreachable.",
    ),
    nf.ED: (
        "Given strings s and t, compute the Levenshtein edit distance with unit insertion, deletion and substitution costs.",
        "PUBLIC ROW TYPES: every row is [i:int,row:list[int]] where row[j] is the edit distance between the first i characters of s and the first j characters of t. "
        "Answer is an integer.",
    ),
}


def solve(family, x):
    if family in LEGACY:
        return legacy.solve(family, x)
    return nf.SOLVERS[family](x)


def symmetry(family, x, rng, j):
    if family in LEGACY:
        return legacy.symmetry_view(family, x, rng, j)
    return nf.SYMMETRY[family](x, rng, j)


def counterfactual(family, x, rng, j):
    if family in LEGACY:
        return legacy.counterfactual(family, x, rng, j)
    return nf.CF[family](x, rng, j)


def neutral(family, x, rng, j):
    if family in LEGACY:
        return legacy.neutral_edit(family, x, rng, j)
    return nf.NEUTRAL[family](x, rng, j)


def counterfactual2(family, x, rng, j):
    if family in LEGACY:
        return legacy.counterfactual2(family, x, rng, j)
    return nf.CF2[family](x, rng, j)


def trace_diff(parent_trace, edited_trace):
    a = [json.dumps(r, separators=(",", ":")) for r in parent_trace["work"]]
    b = [json.dumps(r, separators=(",", ":")) for r in edited_trace["work"]]
    if len(a) != len(b):
        return list(range(min(len(a), len(b))))
    return [i for i, (u, v) in enumerate(zip(a, b)) if u != v]


def load_legacy_templates(ref_paths):
    """Return family -> (system_text, user_prefix) from reference JSONL rows."""
    out = {}
    for path in ref_paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                fam = rec.get("family")
                if fam not in LEGACY or fam in out:
                    continue
                msgs = rec["messages"]
                user = msgs[-1]["content"]
                cut = user.rfind("INSTANCE: ")
                out[fam] = (msgs[0]["content"], user[:cut + len("INSTANCE: ")])
    return out


def messages_for(family, x, legacy_tpl):
    inst = json.dumps(x, separators=(",", ":"), sort_keys=True)
    if family in LEGACY:
        system, prefix = legacy_tpl[family]
    else:
        problem, rows = NEW_PROMPTS[family]
        system = ("Solve the problem. Return exactly one JSON object with work first (a list), then answer. "
                  "Work may be empty. If supplied, its first row is initialization and every other row follows "
                  "the declared field order/types; remaining rows are in your calculation order. "
                  "No Markdown or LaTeX.")
        prefix = f"{problem} {rows} INSTANCE: "
    return [{"role": "system", "content": system},
            {"role": "user", "content": prefix + inst}]


def target_text(trace):
    return json.dumps({"work": trace["work"], "answer": trace["answer"]},
                      separators=(",", ":"))


def difficulty(family, x):
    if family == legacy.GIFT or family == legacy.APPLE or family == legacy.SOCIAL:
        return int(x.get("n", 0))
    if family == nf.SS:
        return len(x["a"])
    if family == nf.SP:
        return int(x["n"])
    if family == nf.ED:
        return len(x["s"])
    return 0
