"""Turn the pulled result JSONs into the manuscript tables and gate verdicts.

Every number in a table comes from a result JSON that eval_bank.py wrote.
The result files carry the tag of the job that produced them, so this
module keeps one explicit map from an arm name to its tag.  A tag may match
several seeds, in which case a cell is the mean over seeds and the row
label carries the count.  Macro accuracy is the mean over families, so a
large family cannot hide a small one.  A file whose rows have no gold is
skipped, because it measured nothing and once produced a silent zero.
"""
import glob
import json
import os

import inline_tables
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(TA, "results")
LATEX = os.path.join(TA, "latex", "tables")

# arm name -> tag prefix; a prefix may match a seed suffix and several files
ARMS = [
    ("L", "g0_L"),
    ("canonical", "trW_canonical_s"),
    ("symmetry", "trW_sym_s"),
    ("counterfactual", "trW_cf_s"),
    ("cors", "trW_cors_s"),
    ("alloc-random", "gA_N"),
    ("alloc-failure", "gA_F"),
    ("trace-full", "trW_trace_s"),
    ("mask-same-pool", "gI_M"),
    ("update-only", "gI_U"),
    ("lambda-four", "gX_X"),
    ("curriculum", "gN_C"),
    ("sparse", "gN_R"),
]
BANKS = [("dev", "dev"), ("ho", "held-out"), ("two", "two-field"),
         ("new", "new fam"), ("nat", "natural"), ("natnew", "new nat")]
OVERRIDE = {("mask-same-pool", "two"): "M2_two"}
MAIN_ARMS = ["L", "canonical", "symmetry", "counterfactual", "cors",
             "alloc-failure", "alloc-random"]


def load_all():
    out = {}
    for p in sorted(glob.glob(os.path.join(RES, "*.json"))):
        name = os.path.basename(p)[:-5]
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if "summary" not in d or "results" not in d:
            continue
        bad = sum(1 for r in d["results"] if r.get("gold") in (None, ""))
        if bad:
            continue
        out[name] = d
    return out


def macro(doc):
    fam = doc["summary"]["by_family"]
    return sum(v["acc"] for v in fam.values()) / max(1, len(fam)), len(fam)


def ok_map(doc):
    return {r["record_id"]: int(bool(r["ok"])) for r in doc["results"] if r.get("record_id")}


def mcnemar(a, b):
    ka, kb = ok_map(a), ok_map(b)
    n01 = n10 = 0
    for k in set(ka) & set(kb):
        if ka[k] and not kb[k]:
            n10 += 1
        elif kb[k] and not ka[k]:
            n01 += 1
    n = n01 + n10
    if n == 0:
        return 0, 0, 1.0
    k = min(n01, n10)
    p = 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, min(1.0, p)


def docs_for(docs, arm, bank):
    tag = dict(ARMS)[arm]
    name = OVERRIDE.get((arm, bank))
    if name:
        return [docs[name]] if name in docs else []
    return [d for n, d in docs.items() if n.startswith(tag) and n.endswith("_" + bank)]


def tex(path, lines):
    name = os.path.basename(path)[4:-4]
    inline_tables.write_table(name, "\n".join(lines) + "\n")



ARMNAME = {"L": "frozen policy", "canonical": "canonical", "symmetry": "symmetry",
           "counterfactual": "counterfactual", "cors": "mixed",
           "alloc-failure": "allocation, mined", "alloc-random": "allocation, uniform",
           "trace-full": "full pool", "mask-same-pool": "masked, mixed pool",
           "update-only": "update weight", "lambda-four": "update weight four",
           "curriculum": "curriculum", "sparse": "three views per root"}


def arm_label(a):
    return ARMNAME.get(a, a)


def table_main(docs, arms, banks):
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Matched token budget. Cells are family macro accuracy in percent, mean over every seed that has a result.}",
             "\\label{tab:main}", "\\resizebox{\\textwidth}{!}{",
             "\\begin{tabular}{l" + "c" * len(banks) + "}", "\\toprule",
             "Method & " + " & ".join(b.replace("_", " ") for b in banks) + " \\\\", "\\midrule"]
    for arm in arms:
        cells, seeds = [], set()
        for bank in banks:
            ds = names_for(docs, arm, bank)
            for n, d in ds:
                seeds.add(seed_of(n))
            vals = [macro(d)[0] for _, d in ds]
            cells.append("%.1f" % (sum(vals) / len(vals)) if vals else "--")
        lines.append("%s ($%d$) & " % (arm_label(arm), len(seeds)) + " & ".join(cells) + " " + chr(92) * 2)
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    tex(os.path.join(LATEX, "tab_main.tex"), lines)


def table_state(docs, arms, banks):
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{State level metrics: percentage of solver rows reproduced and percentage of traces reproduced exactly, mean over seeds. Both need only the bank instance and the solver.}",
             "\\label{tab:state}", "\\resizebox{\\textwidth}{!}{",
             "\\begin{tabular}{l" + "c" * len(banks) + "}", "\\toprule",
             "Method & " + " & ".join(b.replace("_", " ") for b in banks) + " \\\\", "\\midrule"]
    for arm in arms:
        cells = []
        for bank in banks:
            ds = docs_for(docs, arm, bank)
            ra = [d["summary"].get("row_acc") for d in ds if d["summary"].get("row_acc") is not None]
            ta = [d["summary"].get("trace_acc") for d in ds if d["summary"].get("trace_acc") is not None]
            if ra and ta:
                cells.append("%.1f / %.1f" % (sum(ra) / len(ra), sum(ta) / len(ta)))
            else:
                cells.append("--")
        lines.append(arm_label(arm) + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    tex(os.path.join(LATEX, "tab_state.tex"), lines)


def _n(path):
    return sum(1 for line in open(path, encoding="utf-8") if line.strip())


def table_data():
    pools = os.path.join(TA, "data", "pools")
    banks = os.path.join(TA, "data", "banks")
    rows = [("canonical pool", _n(os.path.join(pools, "canonical.jsonl"))),
            ("symmetry pool", _n(os.path.join(pools, "sym.jsonl"))),
            ("counterfactual pool", _n(os.path.join(pools, "cf.jsonl"))),
            ("mixed pool", _n(os.path.join(pools, "cors.jsonl"))),
            ("full pool", _n(os.path.join(pools, "trace.jsonl"))),
            ("mining bank", _n(os.path.join(TA, "data", "mining", "bank.jsonl"))),
            ("dev legacy", _n(os.path.join(banks, "dev_legacy.jsonl"))),
            ("held-out legacy", _n(os.path.join(banks, "heldout_legacy.jsonl"))),
            ("two-field", _n(os.path.join(banks, "dev_two_legacy.jsonl"))),
            ("dev new families", _n(os.path.join(banks, "dev_new.jsonl"))),
            ("natural legacy", _n(os.path.join(banks, "nat_legacy.jsonl"))),
            ("natural new families", _n(os.path.join(banks, "nat_new.jsonl")))]
    half = (len(rows) + 1) // 2
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Data. Pools are rendered training views after deduplication by a content hash, and banks are evaluation rows whose roots are disjoint from every training root. The mixed pool is the construction of the paper, the full pool adds the neutral and two-field views, and the mining bank is the probe set of the allocation, whose instances are structure disjoint from every pool and every bank.}",
             "\\label{tab:data}", "\\resizebox{\\textwidth}{!}{",
             "\\begin{tabular}{lrlr}", "\\toprule",
             "Item & Rows & Item & Rows \\\\", "\\midrule"]
    for k in range(half):
        a = rows[k]
        b = rows[k + half] if k + half < len(rows) else ("", "")
        lines.append("%s & %d & %s & %s \\\\" % (a[0], a[1], b[0], ("%d" % b[1]) if b[0] else ""))
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    tex(os.path.join(LATEX, "tab_data.tex"), lines)


def table_apples():
    p = os.path.join(TA, "analysis", "apples_diagnosis.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p, encoding="utf-8"))
    order = [k for k in ("L", "canonical", "sym", "cf", "cors", "trace") if k in d]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Trace consistency on the recursive family. Parsed traces are re-checked against the doubling recursion and the constant price ratio.}",
             "\\label{tab:apples}", "\\resizebox{\\textwidth}{!}{",
             "\\begin{tabular}{lcccccc}", "\\toprule",
             "Arm & Parsed & Consistent & Consistent and correct & One slip & Multiple slips & Ratio broken \\\\", "\\midrule"]
    name = {"L": "frozen L", "sym": "symmetry", "cf": "counterfactual",
            "cors": "mixed", "trace": "full pool"}
    for k in order:
        r = d[k]
        lines.append("%s & %d & %d & %d & %d & %d & %d \\\\" % (
            name.get(k, k), r["n"], r["consistent"], r["consistent_and_correct"],
            r["one_slip"], r["multi_slip"], r["price_ratio_broken"]))
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    tex(os.path.join(LATEX, "tab_apples.tex"), lines)


def table_ablate(docs, arms, banks):
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Trace level variants against the mixed pool at the same token budget. Cells are family macro accuracy in percent. Each row states the change it makes against the flat objective, and a row that changes the pool as well as the loss names both.}",
             "\\label{tab:ablate}", "\\resizebox{\\textwidth}{!}{",
             "\\begin{tabular}{l" + "c" * len(banks) + "}", "\\toprule",
             "Variant & " + " & ".join(b.replace("_", " ") for b in banks) + " \\\\", "\\midrule"]
    name = {"trace-full": "masked and curriculum, full pool",
            "mask-same-pool": "masked, mixed pool",
            "update-only": "update weight, mixed pool",
            "lambda-four": "update weight four, mixed pool",
            "curriculum": "curriculum, mixed pool",
            "sparse": "three views per root"}
    for arm in arms:
        cells = []
        for bank in banks:
            ds = docs_for(docs, arm, bank)
            cells.append("%.1f" % (sum(macro(d)[0] for d in ds) / len(ds)) if ds else "--")
        lines.append(name.get(arm, arm) + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    tex(os.path.join(LATEX, "tab_ablate.tex"), lines)


def root_of(rec):
    rid = rec.get("record_id") or ""
    return rid.split("/")[0]


def cluster_bootstrap(a, b, n_boot=10000, seed=17, margins=(-2.0, 2.0)):
    """Root clustered bootstrap of macro accuracy difference arm a minus arm b.

    Returns the observed delta, the two sided 95 percent interval and the two
    one sided p values of a TOST at the given margins in percentage points.
    """
    import random
    ka, kb = ok_map(a), ok_map(b)
    clusters = {}
    for r in a["results"]:
        if not r.get("record_id"):
            continue
        clusters.setdefault(root_of(r), []).append(r["record_id"])
    keys = sorted(clusters)
    fam_a = {r["record_id"]: r["family"] for r in a["results"]}
    fam_b = {r["record_id"]: r["family"] for r in b["results"]}
    def score(km, fam, ids):
        by = {}
        for k in ids:
            if k not in km or k not in fam:
                continue
            by.setdefault(fam[k], []).append(km[k])
        if not by:
            return 0.0
        return 100.0 * sum(sum(v) / len(v) for v in by.values()) / len(by)
    common = [k for k in ka if k in kb]
    obs = score(ka, fam_a, common) - score(kb, fam_b, common)
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        pick = [clusters[keys[rng.randrange(len(keys))]] for _ in range(len(keys))]
        ids = [x for part in pick for x in part]
        ids = [k for k in ids if k in ka and k in kb]
        deltas.append(score(ka, fam_a, ids) - score(kb, fam_b, ids))
    deltas.sort()
    lo = deltas[int(0.025 * n_boot)]
    hi = deltas[int(0.975 * n_boot) - 1]
    p_low = sum(1 for d in deltas if d <= margins[0]) / n_boot
    p_high = sum(1 for d in deltas if d >= margins[1]) / n_boot
    return obs, lo, hi, p_low, p_high


def seed_of(name):
    for tok in ("s17", "s23", "s29"):
        if tok in name:
            return tok
    return "s17"


def names_for(docs, arm, bank):
    tag = dict(ARMS)[arm]
    name = OVERRIDE.get((arm, bank))
    if name:
        return [(name, docs[name])] if name in docs else []
    return sorted((n, d) for n, d in docs.items()
                  if n.startswith(tag) and n.endswith("_" + bank))


def table_stats(docs, contrasts):
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Paired statistics on root clusters, per seed. Delta is family macro accuracy in percentage points, the interval is a root clustered bootstrap with ten thousand resamples, p is the exact McNemar test on aligned records, and the last two columns are the one sided p values of a TOST at a two point margin.}",
             "\\label{tab:stats}", "\\resizebox{\\textwidth}{!}{",
             "\\begin{tabular}{llcccccc}", "\\toprule",
             "Contrast & Bank & Seed & Delta & 95 percent interval & McNemar p & TOST low & TOST high \\\\", "\\midrule"]
    for arm_a, arm_b, bank in contrasts:
        da = names_for(docs, arm_a, bank)
        db = names_for(docs, arm_b, bank)
        by_seed = {seed_of(n): d for n, d in db}
        for n, d in da:
            key = seed_of(n)
            e = by_seed.get(key)
            if e is None:
                continue
            obs, lo, hi, p_low, p_high = cluster_bootstrap(d, e)
            _, _, p = mcnemar(d, e)
            lines.append("%s $-$ %s & %s & %s & %+.1f & [%+.1f, %+.1f] & %.3f & %.3f & %.3f \\\\"
                         % (arm_label(arm_a), arm_label(arm_b), bank, key, obs, lo, hi, p, p_low, p_high))
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    tex(os.path.join(LATEX, "tab_stats.tex"), lines)


def main():
    docs = load_all()
    make = "the table markers of main.tex"
    table_data()
    table_apples()
    table_main(docs, MAIN_ARMS, [b for b, _ in BANKS])
    table_state(docs, MAIN_ARMS, [b for b, _ in BANKS])
    table_ablate(docs, ["trace-full", "mask-same-pool", "update-only", "lambda-four",
                        "curriculum", "sparse"], ["dev", "ho", "two", "new", "nat"])
    table_stats(docs, [("cors", "canonical", "dev"), ("cors", "canonical", "ho"),
                       ("cors", "canonical", "two"), ("cors", "canonical", "new"),
                       ("counterfactual", "cors", "ho"), ("counterfactual", "cors", "new"),
                       ("symmetry", "cors", "new"), ("trace-full", "cors", "dev"),
                       ("alloc-failure", "alloc-random", "dev"), ("cors", "L", "dev")])
    print("docs", len(docs), "->", make)
    print("matrix: family macro accuracy, and exact McNemar p against cors")
    print("%-16s" % "arm" + "".join("%9s" % b for b, _ in BANKS))
    ref = "cors"
    for arm in MAIN_ARMS + [a for a, _ in ARMS if a not in MAIN_ARMS]:
        cells, ps = [], []
        for bank, _ in BANKS:
            ds = docs_for(docs, arm, bank)
            if ds:
                cells.append("%9.1f" % (sum(macro(d)[0] for d in ds) / len(ds)))
            else:
                cells.append("%9s" % "--")
            if arm != ref:
                rd = docs_for(docs, ref, bank)
                if ds and rd:
                    p = mcnemar(ds[0], rd[0])[2]
                    ps.append("%s:%.3f" % (bank, p))
        print("%-16s" % arm + "".join(cells) + ("  [" + " ".join(ps) + "]" if ps else ""))


if __name__ == "__main__":
    main()
