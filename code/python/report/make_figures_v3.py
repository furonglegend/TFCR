"""Draw the figure set of the paper from the result JSONs.

Every panel reads results/*.json, so a rerun of the analysis refreshes the
whole set.  The style is shared: no background grid, no top or right spine,
one palette, values labelled on the bars, and vector PDF output.  The scaling
figure appears only when the scaling result files exist.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(TA, "latex", "figures")
RES = os.path.join(TA, "results")
sys.path.insert(0, HERE)
import analyze_results as ar  # noqa: E402

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "font.family": "DejaVu Sans",
    "axes.linewidth": 0.6, "pdf.fonttype": 42,
})
PAL = {"L": "#8C8C8C", "canonical": "#3B6EA5", "symmetry": "#E0912F",
       "counterfactual": "#3E8E5A", "cors": "#B03A48", "canrep": "#7A6FA0"}
LAB = {"L": "frozen L", "canonical": "canonical", "symmetry": "symmetry",
       "counterfactual": "counterfactual", "cors": "mixed", "canrep": "canonical repeated"}
ARMS5 = ["L", "canonical", "symmetry", "counterfactual", "cors"]
BANK = [("dev", "development"), ("ho", "held-out"), ("two", "two-field"),
        ("new", "new families"), ("nat", "natural")]


def style(ax, ticksize=7.5):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(False)
    ax.tick_params(labelsize=ticksize, length=2.5, width=0.6)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def seeds_for(docs, arm, bank):
    return [ar.macro(d)[0] for _, d in ar.names_for(docs, arm, bank)]


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def fig_main(docs):
    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    w = 0.16
    for i, arm in enumerate(ARMS5):
        vals = [mean(seeds_for(docs, arm, b)) for b, _ in BANK]
        xs = [j + (i - 2) * w for j in range(len(BANK))]
        ax.bar(xs, vals, width=w, color=PAL[arm], label=LAB[arm],
               edgecolor="white", linewidth=0.35, zorder=3)
        for x, v in zip(xs, vals):
            if v:
                ax.text(x, v + 0.9, "%.0f" % v, ha="center", va="bottom",
                        fontsize=5.6, color="#333333", zorder=4)
    ax.set_xticks(range(len(BANK)))
    ax.set_xticklabels([n for _, n in BANK])
    ax.set_ylabel("family macro accuracy (percent)")
    ax.set_ylim(0, 72)
    ax.legend(frameon=False, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, 1.13), handlelength=1.1, columnspacing=1.2)
    style(ax)
    fig.tight_layout()
    save(fig, "fig_main")


def fig_families(docs):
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


def fig_apples(diag):
    arms = [a for a in ["L", "canonical", "sym", "cf", "cors", "trace"] if a in diag]
    if not arms:
        return
    cc = [diag[a]["consistent_and_correct"] for a in arms]
    cw = [diag[a]["consistent"] - diag[a]["consistent_and_correct"] for a in arms]
    one = [diag[a]["one_slip"] for a in arms]
    multi = [diag[a]["multi_slip"] for a in arms]
    ratio = [diag[a]["parsed"] - diag[a]["consistent"] - diag[a]["one_slip"] - diag[a]["multi_slip"]
             for a in arms]
    unparsed = [diag[a]["n"] - diag[a]["parsed"] for a in arms]
    names = {"L": "frozen L", "canonical": "canonical", "sym": "symmetry",
             "cf": "counterfactual", "cors": "mixed", "trace": "full pool"}
    cols = ["#2F7D4E", "#8CC08A", "#E0912F", "#B03A48", "#6E5AA0", "#BFBFBF"]
    labs = ["consistent and correct", "consistent but wrong", "one slip",
            "multiple slips", "ratio only", "unparsed"]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    left = [0] * len(arms)
    for vals, col, lab in zip([cc, cw, one, multi, ratio, unparsed], cols, labs):
        ax.barh([names.get(a, a) for a in arms], vals, left=left, color=col,
                label=lab, height=0.62, edgecolor="white", linewidth=0.5, zorder=3)
        left = [a + b for a, b in zip(left, vals)]
    ax.set_xlabel("traces of the recursive family, $n=96$ per policy")
    ax.set_xlim(0, 96)
    ax.invert_yaxis()
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.16),
              handlelength=1.0, columnspacing=0.9, fontsize=6.4)
    style(ax)
    fig.tight_layout()
    save(fig, "fig_apples")


def fig_forest(docs):
    contrasts = [("cors", "canonical", ["dev", "ho", "two", "new"]),
                 ("counterfactual", "cors", ["ho"]),
                 ("symmetry", "cors", ["new"])]
    rows, labels = [], []
    for a, b, banks in contrasts:
        for bank in banks:
            da = {ar.seed_of(n): d for n, d in ar.names_for(docs, a, bank)}
            for n, d in ar.names_for(docs, b, bank):
                s = ar.seed_of(n)
                if s not in da:
                    continue
                obs, lo, hi, _, _ = ar.cluster_bootstrap(da[s], d)
                rows.append((obs, lo, hi, a, b, bank, s))
                labels.append(("%s $-$ %s" % (LAB[a], LAB[b]), bank, s))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    yt, yl = [], []
    y = 0.0
    ccol = {("cors", "canonical"): "#3B6EA5",
            ("counterfactual", "cors"): "#3E8E5A",
            ("symmetry", "cors"): "#B03A48"}
    for obs, lo, hi, a, b, bank, s in rows:
        col = ccol[(a, b)]
        ax.plot([lo, hi], [y, y], color=col, linewidth=1.4, solid_capstyle="round",
                alpha=0.85, zorder=2)
        ax.plot([obs], [y], "o", color=col, markersize=3.4, zorder=3)
        yt.append(y)
        yl.append("%s  %s" % (bank, s))
        y += 1
    ax.axvline(0, color="#666666", linewidth=0.7, linestyle=(0, (3, 3)), zorder=1)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=6.4)
    ax.set_xlabel("difference in family macro accuracy, percentage points")
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.invert_yaxis()
    for lab, col in (("mixed minus canonical", "#3B6EA5"), ("counterfactual minus mixed", "#3E8E5A"),
                     ("symmetry minus mixed", "#B03A48")):
        ax.plot([], [], color=col, linewidth=1.4, label=lab)
    ax.set_ylabel("bank and seed")
    ax.legend(frameon=False, fontsize=6.4, loc="lower right", handlelength=1.4)
    style(ax, ticksize=6.6)
    fig.tight_layout()
    save(fig, "fig_forest")


def fig_state(docs):
    banks = [("dev", "development"), ("ho", "held-out")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for ax, (bank, title) in zip(axes, banks):
        for i, arm in enumerate(ARMS5):
            ra = [d["summary"].get("row_acc") for _, d in ar.names_for(docs, arm, bank)]
            ta = [d["summary"].get("trace_acc") for _, d in ar.names_for(docs, arm, bank)]
            ra = [v for v in ra if v is not None]
            ta = [v for v in ta if v is not None]
            if not ra:
                continue
            ax.plot([i - 0.17, i + 0.17], [mean(ra), mean(ta)], color="#CCCCCC",
                    linewidth=1.4, zorder=1)
            ax.plot([i - 0.17], [mean(ra)], "o", color=PAL[arm], markersize=5, zorder=3)
            ax.plot([i + 0.17], [mean(ta)], "s", color=PAL[arm], markersize=4.2,
                    markerfacecolor="white", markeredgewidth=1.1, zorder=3)
        ax.set_xticks(range(len(ARMS5)))
        ax.set_xticklabels([LAB[a] for a in ARMS5], rotation=18, ha="right")
        ax.set_title(title, pad=6)
        ax.set_xlim(-0.6, len(ARMS5) - 0.4)
        style(ax)
    axes[0].set_ylabel("percent")
    axes[0].plot([], [], "o", color="#555555", label="rows reproduced")
    axes[0].plot([], [], "s", color="white", markeredgecolor="#555555", label="traces exact")
    axes[0].legend(frameon=False, fontsize=6.4, loc="lower left", handlelength=0.9)
    fig.tight_layout()
    save(fig, "fig_state")


def fig_seeds(docs):
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    for i, arm in enumerate(ARMS5):
        vals = seeds_for(docs, arm, "dev")
        if not vals:
            continue
        xs = [i + (k - 1) * 0.09 for k in range(len(vals))]
        ax.plot([i - 0.22, i + 0.22], [mean(vals)] * 2, color=PAL[arm],
                linewidth=1.6, zorder=2)
        ax.plot(xs, vals, "o", color=PAL[arm], markersize=3.2, alpha=0.9, zorder=3)
    ax.set_xticks(range(len(ARMS5)))
    ax.set_xticklabels([LAB[a] for a in ARMS5])
    ax.set_ylabel("development macro accuracy")
    ax.set_ylim(0, 50)
    style(ax)
    fig.tight_layout()
    save(fig, "fig_seeds")


def fig_heatmap(docs):
    fams = ["1399_B. Gifts Fixing", "632_A. Grandma Laura and Apples",
            "1234_B2. Social Network (hard version)", "ss_Subset Sum",
            "sp_Shortest Path", "ed_Edit Distance"]
    short = ["gifts", "apples", "social", "subset", "spath", "edit"]
    grid = []
    for arm in ARMS5:
        row = []
        for fam in fams:
            v = []
            for bank in ("dev", "new"):
                for _, d in ar.names_for(docs, arm, bank):
                    bf = d["summary"]["by_family"].get(fam)
                    if bf is not None:
                        v.append(bf["acc"])
            row.append(mean(v))
        grid.append(row)
    if not any(any(r) for r in grid):
        return
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    im = ax.imshow(grid, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels(short)
    ax.set_yticks(range(len(ARMS5)))
    ax.set_yticklabels([LAB[a] for a in ARMS5])
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, "%.0f" % v, ha="center", va="center", fontsize=6.6,
                    color="white" if v > 55 else "#222222")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=7.2)
    cb = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.4, length=2)
    cb.set_label("accuracy", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_heatmap")


def fig_tradeoff(docs):
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for arm in ARMS5:
        xs = seeds_for(docs, arm, "nat")
        ys = seeds_for(docs, arm, "dev")
        for x, y in zip(xs, ys):
            ax.plot([x], [y], "o", color=PAL[arm], markersize=4.2, alpha=0.85, zorder=3)
        if xs and ys:
            off = {"L": (6, 4), "canonical": (7, -8), "symmetry": (7, 4),
                   "counterfactual": (-6, 10), "cors": (6, -9)}[arm]
            ax.annotate(LAB[arm], (mean(xs), mean(ys)), textcoords="offset points",
                        xytext=off, fontsize=6.6, color=PAL[arm])
    ax.set_xlabel("natural accuracy, original families")
    ax.set_ylabel("counterfactual accuracy, development")
    style(ax)
    fig.tight_layout()
    save(fig, "fig_tradeoff")


def fig_scaling():
    files = [f for f in os.listdir(RES) if f.startswith("sc_") and f.endswith(".json")]
    if not files:
        print("no scaling results yet")
        return
    pts = {}
    for f in files:
        try:
            d = json.load(open(os.path.join(RES, f), encoding="utf-8"))
        except Exception:
            continue
        if "summary" not in d or "results" not in d:
            continue
        tag = d.get("tag") or f[:-5]
        while tag.startswith("sc_"):
            tag = tag[3:]
        parts = [x for x in tag.split("_") if x]
        if parts[0] not in ("canonical", "cors", "canrep"):
            continue
        arm = parts[0]
        budget = int(parts[1][1:]) / 1000.0
        bank = parts[-1]
        acc, _ = ar.macro(d)
        pts.setdefault((arm, bank), {}).setdefault(budget, []).append(acc)
    docs = ar.load_all()
    for arm, tag in (("canonical", "trW_canonical_s"), ("cors", "trW_cors_s")):
        for bank in ("dev", "ho", "nat"):
            for n, d in sorted(docs.items()):
                if n.startswith(tag) and n.endswith("_" + bank):
                    acc, _ = ar.macro(d)
                    pts.setdefault((arm, bank), {}).setdefault(1.2, []).append(acc)
    need = [(arm, bank) for arm in ('canonical', 'cors') for bank in ('dev', 'ho', 'nat')]
    short = [(a, b, len(pts.get((a, b), {}))) for a, b in need if len(pts.get((a, b), {})) < 2]
    if short:
        print('scaling incomplete', short)
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.3), sharey=False)
    panels = [("dev", "development"), ("ho", "held-out"), ("nat", "natural")]
    for ax, (bank, title) in zip(axes, panels):
        for arm in ("canonical", "canrep", "cors"):
            d = pts.get((arm, bank), {})
            if not d or (arm == "canrep" and len(d) < 2):
                continue
            xs = sorted(d)
            ys = [mean(d[x]) for x in xs]
            ax.plot(xs, ys, "--s" if arm == "canrep" else "-o", color=PAL[arm],
                    label=LAB[arm], markersize=3.2 if arm == "canrep" else 3.6,
                    linewidth=1.4 if arm == "canrep" else 1.6, zorder=3)
        ax.set_xscale("log")
        ax.set_title(title, pad=5)
        ax.set_xlabel("supervised tokens (millions)")
        ax.set_xticks([0.6, 1.2, 2.4])
        ax.set_xticklabels(["0.6", "1.2", "2.4"])
        ax.minorticks_off()
        ax.set_xlim(0.5, 2.9)
        style(ax)
    axes[0].set_ylabel("family macro accuracy")
    axes[0].legend(frameon=False, fontsize=6.6, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_scaling")


def main():
    docs = ar.load_all()
    p = os.path.join(TA, "analysis", "apples_diagnosis.json")
    diag = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    fig_main(docs)
    fig_families(docs)
    fig_apples(diag)
    fig_forest(docs)
    fig_state(docs)
    fig_seeds(docs)
    fig_heatmap(docs)
    fig_tradeoff(docs)
    fig_scaling()


if __name__ == "__main__":
    main()
