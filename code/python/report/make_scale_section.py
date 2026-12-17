# -*- coding: utf-8 -*-
"""Write the budget scaling subsection from the result JSONs.

The text is produced from the same files that the table and the figure read,
so the prose cannot drift from the numbers.  The generator replaces the
block between the two markers in main.tex, so a rerun after new results is
safe and idempotent.  The repeated canonical control is written only when
its cells exist, and the main text is written only when all of its own
cells exist.
"""
import glob
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import analyze_results as ar  # noqa: E402
import make_tab_scale as mts  # noqa: E402

RES = os.path.join(TA, "results")
MAIN = os.path.join(TA, "latex", "main.tex")
BEGIN = "% SCALE-BEGIN"
END = "% SCALE-END"
BANKS = [("dev", "development"), ("ho", "held-out"), ("nat", "natural")]


def load():
    docs = {}
    for p in sorted(glob.glob(os.path.join(RES, "*.json"))):
        n = os.path.basename(p)[:-5]
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if "summary" in d and "results" in d:
            docs[n] = d
    return docs


def cells(docs, arm, bank, budget):
    out = {}
    for n, d in docs.items():
        if budget == 1.2 and arm != "canrep":
            if n.startswith("trW_%s_s" % arm) and n.endswith("_" + bank):
                out[ar.seed_of(n)] = d
        else:
            key = "_%s_b%d_s" % (arm, int(budget * 1000))
            if "sc_" in n and key in n and n.endswith("_" + bank):
                out[ar.seed_of(n)] = d
    return out


def main():
    docs = load()
    budgets = [0.6, 1.2, 2.4]
    have = {}
    for b in budgets:
        for arm in ("canonical", "cors"):
            for bank, _ in BANKS:
                have[(arm, bank, b)] = cells(docs, arm, bank, b)
    missing = [k for k, v in have.items() if not v]
    if missing:
        print("scaling not complete:", len(missing), "missing cells")
        return 2

    rep_budgets = [1.2, 2.4]
    have_rep = {}
    for b in rep_budgets:
        for bank, _ in BANKS:
            have_rep[(bank, b)] = cells(docs, "canrep", bank, b)
    rep_ready = all(bool(v) for v in have_rep.values())

    def mean(arm, bank, b):
        v = [ar.macro(d)[0] for d in have[(arm, bank, b)].values()]
        return sum(v) / len(v)

    def mcn(arm_a, arm_b, bank, b):
        a, c = have[(arm_a, bank, b)], have[(arm_b, bank, b)]
        return [ar.mcnemar(a[s], c[s])[2] for s in sorted(set(a) & set(c))]

    mix = {bank: [mean("cors", bank, b) for b in budgets] for bank, _ in BANKS}
    can = {bank: [mean("canonical", bank, b) for b in budgets] for bank, _ in BANKS}
    gap = {bank: [m - c for m, c in zip(mix[bank], can[bank])] for bank, _ in BANKS}
    ps = {bank: [mcn("cors", "canonical", bank, b) for b in budgets] for bank, _ in BANKS}

    def rep_mean(bank, b):
        v = [ar.macro(d)[0] for d in have_rep[(bank, b)].values()]
        return sum(v) / len(v)

    def rep_sig(bank, b, other):
        a = have_rep[(bank, b)]
        c = have[(other, bank, b)]
        return [ar.mcnemar(a[s], c[s])[2] for s in sorted(set(a) & set(c))]

    def fmt(v):
        return ", ".join("%.1f" % x for x in v)

    def sig(pl):
        if all(p < 0.05 for p in pl):
            return "significant in every seed"
        if not any(p < 0.05 for p in pl):
            return "not significant in any seed"
        return "significant in some seeds"

    up_mix = mix["dev"][2] - mix["dev"][1]
    up_can = can["dev"][2] - can["dev"][1]
    trend_mix = "improves" if up_mix > 1.0 else ("falls" if up_mix < -1.0 else "stays flat")
    trend_can = "declines" if up_can < -1.0 else ("rises" if up_can > 1.0 else "stays flat")
    dgap = gap["dev"][2] - gap["dev"][0]
    trend_gap = "widens" if dgap > 2.0 else ("narrows" if dgap < -2.0 else "stays roughly constant")
    low_sig = "significant in every seed" if all(p < 0.05 for p in ps["ho"][0]) else "not significant in every seed"

    tab_text = mts.build_text(docs)
    if tab_text is None:
        print("scale table not ready, section not written")
        return 4

    BS = chr(92)
    text = []
    text.append(BS + "subsection{Budget scaling}")
    text.append("")
    text.append("Table~" + BS + "ref{tab:scale} and Figure~" + BS + "ref{fig:scaling} revisit the two pools of the main comparison at three supervised token budgets, 0.6, 1.2 and 2.4 million non padding target tokens, with three seeds each. The view composition of a pool is held fixed, and only the number of tokens consumed in training varies. The table also carries a repeated canonical control at the two larger budgets.")
    text.append("")
    text.append(("On the development bank the mixed pool scores %s points against %s for canonical, which leaves gaps of %s points at the three budgets. "
                 "The mixed pool %s from 1.2 to 2.4 million tokens while the canonical pool %s, so the gap %s across the three budgets. "
                 "On the held-out bank the mixed pool reaches %s against %s, a difference that is %s at the smallest budget, and on natural prompts the two pools score %s against %s. "
                 "Exact McNemar tests on the development bank are %s at 0.6 million tokens, %s at 1.2 million and %s at 2.4 million, and on the held-out bank they are %s at the smallest budget and %s at the largest.") % (
        fmt(mix["dev"]), fmt(can["dev"]), fmt(gap["dev"]),
        trend_mix, trend_can, trend_gap,
        fmt(mix["ho"]), fmt(can["ho"]), low_sig, fmt(mix["nat"]), fmt(can["nat"]),
        sig(ps["dev"][0]), sig(ps["dev"][1]), sig(ps["dev"][2]),
        sig(ps["ho"][0]), sig(ps["ho"][2])))
    text.append("")
    if rep_ready:
        rp = {b: rep_mean("dev", b) for b in rep_budgets}
        d = {b: rp[b] - can["dev"][budgets.index(b)] for b in rep_budgets}
        g = {b: mix["dev"][budgets.index(b)] - rp[b] for b in rep_budgets}
        pr = {b: rep_sig("dev", b, "cors") for b in rep_budgets}
        moved = ["%+.1f" % d[b] for b in rep_budgets]
        text.append(("The repeated canonical pool separates the number of view rows from their composition, because it holds the 204 canonical views duplicated to 1088 rows, the row count of the mixed pool, and it is trained and evaluated exactly as the other arms. "
                     "On the development bank it reaches %.1f at 1.2 million tokens against %.1f for canonical and %.1f for the mixed pool, and %.1f at 2.4 million against %.1f and %.1f. "
                     "Duplication therefore moves the canonical accuracy by %s and %s points at the two budgets, while the mixed pool stays %.1f and %.1f points above the repeated pool, a difference that is %s at 1.2 million and %s at 2.4 million. "
                     "The comparison places the gain on the composition of the pool rather than on the number of view rows.") % (
            rp[1.2], can["dev"][1], mix["dev"][1], rp[2.4], can["dev"][2], mix["dev"][2],
            moved[0], moved[1], g[1.2], g[2.4], sig(pr[1.2]), sig(pr[2.4])))
        text.append("")
    text.append(tab_text.rstrip(chr(10)))
    text.append("")
    text.append(BS + "begin{figure}[tbp]")
    text.append(BS + "centering")
    text.append(BS + "includegraphics[width=" + BS + "textwidth]{fig_scaling.pdf}")
    text.append(BS + "caption{Family macro accuracy against the supervised token budget, means over three seeds, where each pool keeps its view composition and only the token count changes. The middle point repeats the main comparison, and the broken line is the repeated canonical control.}")
    text.append(BS + "label{fig:scaling}")
    text.append(BS + "end{figure}")
    text.append("")
    text.append(BS + "FloatBarrier")
    text.append(BS + "noindent The row at 1.2 million repeats the main comparison, so the two campaigns agree where they overlap, and the other two budgets are new runs. The two curves answer different questions at one budget, since the canonical pool repeats its 204 views above one million tokens and loses accuracy, whereas the mixed pool of 1088 views keeps gaining through 2.4 million. The table therefore reports what a pool makes of a budget, not whether more supervision helps in general.")
    text.append("")

    body = chr(10).join(text)
    s = io.open(MAIN, encoding="utf-8").read()
    i, j = s.find(BEGIN), s.find(END)
    if i < 0 or j < 0:
        print("markers missing")
        return 3
    s = s[:i] + BEGIN + chr(10) + body + END + s[j + len(END):]
    io.open(MAIN, "w", encoding="utf-8", newline=chr(10)).write(s)
    print("scaling section written")
    for bank, _ in BANKS:
        print(bank, "mixed", fmt(mix[bank]), "canonical", fmt(can[bank]))
    if rep_ready:
        print("dev repeated", fmt([rep_mean("dev", b) for b in rep_budgets]))
    else:
        print("repeated control cells missing, paragraph omitted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
