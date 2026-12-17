"""Paired statistics for the scaling campaign: mixed minus canonical per budget.

For each budget and each bank the script aligns the seeds that have both
arms, takes the root clustered bootstrap of the macro difference and the
exact McNemar test on the aligned records, and prints one line per cell.
It writes results/scale_stats.json so the manuscript text can quote it.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import analyze_results as ar  # noqa: E402

RES = os.path.join(TA, "results")


def pick(docs, arm, bank, budget):
    if budget == 1.2:
        tag = "trW_%s_s" % arm
    else:
        key = "_%s_b%d_s" % (arm, int(budget * 1000))
    if budget != 1.2:
        return {ar.seed_of(n): d for n, d in docs.items()
                if "sc_" in n and key in n and n.endswith("_" + bank)}
    return {ar.seed_of(n): d for n, d in docs.items()
            if n.startswith(tag) and n.endswith("_" + bank)}


def main():
    docs = ar.load_all()
    out = {}
    for budget in (0.6, 1.2, 2.4):
        for bank in ("dev", "ho", "nat"):
            a = pick(docs, "cors", bank, budget)
            b = pick(docs, "canonical", bank, budget)
            for seed in sorted(set(a) & set(b)):
                d, lo, hi, _, _ = ar.cluster_bootstrap(a[seed], b[seed])
                _, _, p = ar.mcnemar(a[seed], b[seed])
                line = {"budget": budget, "bank": bank, "seed": seed,
                        "delta": round(d, 2), "lo": round(lo, 2),
                        "hi": round(hi, 2), "p": p}
                out.setdefault("%.1fM/%s" % (budget, bank), []).append(line)
                print("%.1fM %-3s %s delta %+5.1f [%+5.1f, %+5.1f] p=%.3f"
                      % (budget, bank, seed, d, lo, hi, p))
    with open(os.path.join(RES, "scale_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("wrote results/scale_stats.json")


if __name__ == "__main__":
    main()
