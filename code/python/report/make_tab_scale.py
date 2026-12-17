"""Emit tab_scale.tex: family macro accuracy against the supervised token budget.

Rows are the two pools at each budget plus the repeated canonical control at
the two budgets where it was run, cells are means over the seeds that have
a result, and the last column is the gap over the canonical pool on the
development bank.  The 1.2M anchor of the main pools comes from the main
campaign, the other budgets and the control come from the scaling campaign,
and every cell is read from result JSONs.
"""
import glob
import json
import os

B = chr(92)
HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(TA, "results")
LATEX = os.path.join(TA, "latex", "tables")
BANKS = [("dev", "dev"), ("ho", "held-out"), ("nat", "natural")]


def load():
    docs = {}
    for p in sorted(glob.glob(os.path.join(RES, "*.json"))):
        name = os.path.basename(p)[:-5]
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if "summary" in d and "results" in d:
            docs[name] = d
    return docs


def macro(d):
    fam = d["summary"]["by_family"]
    return sum(v["acc"] for v in fam.values()) / max(1, len(fam))


def cells(docs, arm, bank, budget):
    out = []
    if budget == 1.2 and arm != "canrep":
        tag = "trW_%s_s" % arm
        for n, d in sorted(docs.items()):
            if n.startswith(tag) and n.endswith("_" + bank):
                out.append(macro(d))
    else:
        key = "_%s_b%d_s" % (arm, int(budget * 1000))
        for n, d in sorted(docs.items()):
            if "sc_" in n and key in n and n.endswith("_" + bank):
                out.append(macro(d))
    return out


def build_text(docs=None):
    docs = load() if docs is None else docs
    budgets = [0.6, 1.2, 2.4]
    order = [("canonical", "canonical", True), ("canrep", "canonical repeated", False),
             ("cors", "mixed", True)]
    rows = []
    for b in budgets:
        for arm, lab, everywhere in order:
            if not everywhere and b == 0.6:
                continue
            vals = []
            for bank, _ in BANKS:
                v = cells(docs, arm, bank, b)
                vals.append(sum(v) / len(v) if v else None)
            gap = None
            if arm != "canonical" and vals[0] is not None:
                c = cells(docs, "canonical", "dev", b)
                a = cells(docs, arm, "dev", b)
                if c and a:
                    gap = sum(a) / len(a) - sum(c) / len(c)
            rows.append((b, lab, vals, gap))
    if not any(r[3] is not None for r in rows if r[0] != 1.2):
        print("scaling rows not ready")
        return None
    if any(v is None for _, _, vals, _ in rows for v in vals):
        print("scaling rows incomplete, table not written")
        return None
    lines = [B + "begin{table}[tbp]", B + "centering",
             B + "caption{Family macro accuracy against the supervised token budget, means over seeds. The last column is the gap over the canonical pool of the same budget on the development bank and is empty for the canonical rows. The 1.2M canonical and mixed rows are the main campaign, the other rows are the scaling campaign, and canonical repeated duplicates the 204 canonical views to 1088 rows, the row count of the mixed pool.}",
             B + "label{tab:scale}", B + "resizebox{" + B + "textwidth}{!}{",
             B + "begin{tabular}{llcccc}", B + "toprule",
             "Budget & Pool & dev & held-out & natural & gap dev " + B * 2, B + "midrule"]
    for b, lab, vals, gap in rows:
        def f(x):
            return "%.1f" % x if x is not None else "--"
        lines.append("%.1fM & %s & %s & %s & %s & %s %s" % (
            b, lab, f(vals[0]), f(vals[1]), f(vals[2]),
            ("%+.1f" % gap) if gap is not None else "", B * 2))
        if lab == "mixed":
            lines.append(B + "midrule")
    lines += [B + "bottomrule", B + "end{tabular}}", B + "end{table}"]
    return chr(10).join(lines) + chr(10)


def main():
    text = build_text()
    print("tab_scale ready" if text else "tab_scale not ready")


if __name__ == "__main__":
    main()
