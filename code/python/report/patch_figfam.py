# -*- coding: utf-8 -*-
"""Replace fig_families with vertical grouped bars that stay readable."""
import io

P = r"E:\pyproject\rldata\tracealloc\python\report\make_figures_v3.py"
s = io.open(P, encoding="utf-8").read()

start = s.find("def fig_families(docs):")
end = s.find("def fig_apples(diag):")
assert start > 0 and end > start

new = '''def fig_families(docs):
    fams = ["1399_B. Gifts Fixing", "632_A. Grandma Laura and Apples",
            "1234_B2. Social Network (hard version)", "ss_Subset Sum",
            "sp_Shortest Path", "ed_Edit Distance"]
    short = ["gifts", "apples", "social", "subset", "spath", "edit"]
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    w = 0.16
    for i, arm in enumerate(ARMS5):
        vals = []
        for fam in fams:
            v = []
            for bank in ("dev", "new"):
                for _, d in ar.names_for(docs, arm, bank):
                    bf = d["summary"]["by_family"].get(fam)
                    if bf is not None:
                        v.append(bf["acc"])
            vals.append(mean(v))
        xs = [j + (i - 2) * w for j in range(len(fams))]
        ax.bar(xs, vals, width=w, color=PAL[arm], label=LAB[arm],
               edgecolor="white", linewidth=0.35, zorder=3)
        for x, v in zip(xs, vals):
            if v:
                ax.text(x, v + 1.2, "%.0f" % v, ha="center", va="bottom",
                        fontsize=5.4, color="#333333", zorder=4)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels(short)
    ax.set_ylabel("family accuracy (percent)")
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, 1.14), handlelength=1.1, columnspacing=1.2)
    style(ax)
    fig.tight_layout()
    save(fig, "fig_families")


'''
s = s[:start] + new + s[end:]
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("fig_families rewritten")
