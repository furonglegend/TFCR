"""Draw the two data figures of the paper from the result JSONs.

Figure 1 groups family macro accuracy by bank for the five main arms, with
one colour per arm and no background grid.  Figure 2 breaks the predicted
traces of the recursive family into consistent and correct, one slip,
multiple slips and unparsed, as stacked bars per arm.  Every value comes
from results/, so a rerun of the analysis refreshes both figures.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(TA, "latex", "figures")
sys.path.insert(0, HERE)
import analyze_results as ar  # noqa: E402

PAL = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(False)
    ax.tick_params(labelsize=8)


def fig_main():
    docs = ar.load_all()
    arms = ["L", "canonical", "symmetry", "counterfactual", "cors"]
    labels = ["frozen L", "canonical", "symmetry", "counterfactual", "mixed"]
    banks = ["dev", "ho", "two", "new", "nat"]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    w = 0.16
    for i, arm in enumerate(arms):
        vals = []
        for b in banks:
            ds = ar.names_for(docs, arm, b)
            vals.append(sum(ar.macro(d)[0] for _, d in ds) / len(ds) if ds else 0.0)
        xs = [j + (i - 2) * w for j in range(len(banks))]
        ax.bar(xs, vals, width=w, color=PAL[i], label=labels[i],
               edgecolor="white", linewidth=0.3)
    ax.set_xticks(range(len(banks)))
    ax.set_xticklabels(["dev", "held-out", "two-field", "new fam", "natural"])
    ax.set_ylabel("family macro accuracy", fontsize=8)
    ax.set_ylim(0, 65)
    ax.legend(frameon=False, fontsize=7, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.02))
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_main.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_apples():
    p = os.path.join(TA, "analysis", "apples_diagnosis.json")
    if not os.path.exists(p):
        print("no apples diagnosis yet")
        return
    d = json.load(open(p, encoding="utf-8"))
    arms = [a for a in ["L", "canonical", "sym", "cf", "cors", "trace"] if a in d]
    cc = [d[a]["consistent_and_correct"] for a in arms]
    one = [d[a]["one_slip"] for a in arms]
    multi = [d[a]["multi_slip"] for a in arms]
    unparsed = [d[a]["n"] - d[a]["parsed"] for a in arms]
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    ax.barh(arms, cc, color="#55A868", label="consistent and correct", height=0.55)
    ax.barh(arms, one, left=cc, color="#DD8452", label="one slip", height=0.55)
    ax.barh(arms, multi, left=[a + b for a, b in zip(cc, one)], color="#C44E52",
            label="multiple slips", height=0.55)
    ax.barh(arms, unparsed, left=[a + b + c for a, b, c in zip(cc, one, multi)],
            color="#B0B0B0", label="unparsed", height=0.55)
    ax.set_xlabel("traces of the recursive family", fontsize=8)
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.16))
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_apples.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_families():
    docs = ar.load_all()
    arms = ["L", "canonical", "symmetry", "counterfactual", "cors"]
    labels = ["frozen L", "canonical", "symmetry", "counterfactual", "mixed"]
    fams = ["1399_B. Gifts Fixing", "632_A. Grandma Laura and Apples",
            "1234_B2. Social Network (hard version)", "ss_Subset Sum",
            "sp_Shortest Path", "ed_Edit Distance"]
    short = ["gifts", "apples", "social", "subset", "spath", "edit"]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    w = 0.16
    for i, arm in enumerate(arms):
        vals = []
        for fam in fams:
            v = []
            for bank in ("dev", "new"):
                for _, d in ar.names_for(docs, arm, bank):
                    bf = d["summary"]["by_family"].get(fam)
                    if bf is not None:
                        v.append(bf["acc"])
            vals.append(sum(v) / len(v) if v else 0.0)
        xs = [j + (i - 2) * w for j in range(len(fams))]
        ax.bar(xs, vals, width=w, color=PAL[i], label=labels[i],
               edgecolor="white", linewidth=0.3)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels(short)
    ax.set_ylabel("accuracy on the dev bank", fontsize=8)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=7, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.02))
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_families.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    fig_main()
    fig_families()
    fig_apples()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
