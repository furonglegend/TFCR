"""Journal-style figures F2..F10 for the TRACE-ALLOC paper.

Every figure function reads REAL JSON artifacts (eval_unified JSONs,
cost.json, and the training-agent artifacts allocation_history.json /
grad_similarity.json / length_extrapolation.json / state_examples.json) and
raises MissingDataError with an explicit message when its inputs are absent.
NOTHING is ever plotted synthetically.

Style contract (reviewer): vector PDF + PNG, no background grid, no
chartjunk, colorblind-safe palette (Okabe-Ito), consistent fonts and axis
ranges within a figure, legend outside the plotting area where possible.

Data sources per figure (all under --data-dir unless noted):
  F2  eval JSONs with meta.budget          (--eval-dir; token-budget scaling)
  F3  eval JSONs with meta.natural_share   (--eval-dir; natural-vs-CF Pareto)
  F4  allocation_history.json              (allocation evolution per epoch)
  F5  grad_similarity.json                 (gradient cosine heatmap)
  F6  length_extrapolation.json            (length extrapolation)
  F7  state_examples.json                  (dependency-aware propagation)
  F8  eval JSONs with results[].parent_ok  (--eval-dir; error transitions)
  F9  eval JSONs bank_type=compose         (--eval-dir; 1..4 edits)
  F10 cost.json + eval JSONs               (--data-dir/cost.json; cost frontier)
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
STATS_PATH = HERE.parent / "stats" / "stats.py"
DEFAULT_DATA_DIR = HERE.parent.parent / "results"
DEFAULT_EVAL_DIR = DEFAULT_DATA_DIR / "eval"
DEFAULT_OUT = DEFAULT_DATA_DIR / "figures"

# Okabe-Ito colorblind-safe palette
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9",
           "#999999", "#000000"]

FONT = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.grid": False, "figure.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight"}


class MissingDataError(FileNotFoundError):
    """Raised when a figure's real-data inputs are absent."""


def load_stats():
    spec = importlib.util.spec_from_file_location("tracealloc_stats_fig", str(STATS_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def require(cond, msg):
    if not cond:
        raise MissingDataError(msg)


def load_json(path, what):
    p = Path(path)
    if not p.exists():
        raise MissingDataError(f"{what}: expected JSON not found: {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise MissingDataError(f"{what}: unreadable JSON {p}: {e}")


def load_eval_docs(eval_dir):
    d = Path(eval_dir)
    if not d.exists():
        raise MissingDataError(f"eval dir not found: {d}")
    docs = []
    for p in sorted(d.glob("evalunified_*.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(doc, dict) and "results" in doc and "meta" in doc:
            doc["_path"] = str(p)
            docs.append(doc)
    if not docs:
        raise MissingDataError(f"no evalunified_*.json with meta+results in {d}")
    return docs


def macro_pct(doc):
    v = (doc.get("overall") or {}).get("macro")
    if v is None:
        pf = doc.get("per_family") or {}
        accs = [x["accuracy"] for x in pf.values() if x.get("n") and x.get("accuracy") is not None]
        v = (sum(accs) / len(accs)) if accs else None
    if v is None:
        return None
    v = float(v)
    return v * 100.0 if v <= 1.0 else v


def worst_pct(doc):
    v = (doc.get("overall") or {}).get("worst_family")
    if v is None:
        return None
    v = float(v)
    return v * 100.0 if v <= 1.0 else v


def rows_of(doc):
    rows = []
    for r in doc.get("results", []):
        rr = dict(r)
        if rr.get("root_id") is None:
            rr["root_id"] = rr.get("row_key")
        rows.append(rr)
    return rows


def setup_style():
    plt.rcParams.update(FONT)


def savefig(fig, out_dir, name):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pdf = out / f"fig_{name}.pdf"
    png = out / f"fig_{name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    print(f"wrote {pdf} and {png}")


def _ci_band(stats, rows, reps, seed):
    b = stats.clustered_bootstrap(rows, None, key="root_id", reps=reps,
                                  stat="macro_a", seed=seed)
    return b["ci95"]


# --------------------------------------------------------------------------
def f2_budget_scaling(eval_dir, out_dir, args):
    docs = load_eval_docs(eval_dir)
    budgeted = [d for d in docs if (d.get("meta") or {}).get("budget") is not None
                and (d.get("meta") or {}).get("decode", "greedy") == "greedy"]
    require(budgeted, f"F2: no eval JSON carries meta.budget (looked in {eval_dir}); "
                      "run eval_unified.py with budget-tagged arms first")
    stats = load_stats()
    series = {}
    for d in budgeted:
        m = d["meta"]
        method = m.get("method") or m.get("tag", "run")
        kind = m.get("budget_kind", "roots")
        series.setdefault((method, kind), []).append(d)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for i, ((method, kind), ds) in enumerate(sorted(series.items())):
        pts = []
        for d in ds:
            macro = macro_pct(d)
            require(macro is not None, f"F2: eval JSON without macro accuracy: {d['_path']}")
            ci = _ci_band(stats, rows_of(d), args.reps, args.seed)
            pts.append((float(d["meta"]["budget"]), macro, ci))
        pts.sort()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        lo = [p[2][0] for p in pts]
        hi = [p[2][1] for p in pts]
        c = PALETTE[i % len(PALETTE)]
        ax.plot(xs, ys, "-o", color=c, markersize=3.5, linewidth=1.3, label=method)
        ax.fill_between(xs, lo, hi, color=c, alpha=0.18, linewidth=0)
    ax.set_xlabel(f"training budget ({sorted({k for (_, k) in series})[0]})")
    ax.set_ylabel("family-macro accuracy (%)")
    ax.set_xlim(left=0)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.22),
              ncol=min(4, len(labels)), frameon=False)
    fig.tight_layout()
    savefig(fig, out_dir, "f2_budget_scaling")


def f3_pareto(eval_dir, out_dir, args):
    docs = load_eval_docs(eval_dir)
    pts = [d for d in docs if (d.get("meta") or {}).get("natural_share") is not None]
    require(pts, f"F3: no eval JSON carries meta.natural_share (looked in {eval_dir}); "
                 "tag allocations in the run meta before plotting the Pareto frontier")
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    by_method = {}
    for d in pts:
        m = d["meta"]
        method = m.get("method") or m.get("tag", "run")
        macro = macro_pct(d)
        require(macro is not None, f"F3: eval JSON without macro accuracy: {d['_path']}")
        by_method.setdefault(method, []).append(
            (float(m["natural_share"]), macro, float(m.get("budget", 0)) or 0.0))
    all_pts = []
    for i, (method, lst) in enumerate(sorted(by_method.items())):
        lst.sort()
        c = PALETTE[i % len(PALETTE)]
        # marker by budget tier so allocations and budgets are both visible
        budgets = sorted({b for (_, _, b) in lst})
        for j, (x, y, b) in enumerate(lst):
            mk = "o^svD"[budgets.index(b) % 5]
            ax.scatter([x], [y], marker=mk, s=26, color=c, edgecolors="none",
                       label=method if j == 0 else None, zorder=3)
            all_pts.append((x, y, method))
        xs = [p[0] for p in lst]
        ys = [p[1] for p in lst]
        ax.plot(xs, ys, "-", color=c, linewidth=0.9, alpha=0.6, zorder=2)
    # Pareto frontier over all points (maximize natural share AND macro)
    front = [p for p in all_pts
             if not any(q[0] >= p[0] and q[1] >= p[1] and (q[0], q[1]) != (p[0], p[1])
                        for q in all_pts)]
    front.sort()
    if len(front) > 1:
        ax.step([p[0] for p in front], [p[1] for p in front], where="post",
                color="#000000", linewidth=1.0, linestyle=":", label="Pareto frontier",
                zorder=1)
    ax.set_xlabel("natural-data share of the training mix")
    ax.set_ylabel("family-macro accuracy (%)")
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(list(uniq.values()), list(uniq.keys()), loc="upper center",
              bbox_to_anchor=(0.5, 1.24), ncol=min(4, len(uniq)), frameon=False)
    fig.tight_layout()
    savefig(fig, out_dir, "f3_pareto")


def f4_allocation(data_dir, out_dir, args):
    art = load_json(Path(data_dir) / "allocation_history.json",
                    "F4 allocation history")
    runs = art.get("runs") if isinstance(art, dict) else art
    require(isinstance(runs, list) and runs,
            "F4: allocation_history.json has no non-empty 'runs' list")
    fams = sorted({r["family"] for r in runs if r.get("family")})
    require(fams, "F4: no run in allocation_history.json carries a family")
    fig, axes = plt.subplots(1, len(fams), figsize=(3.1 * len(fams), 2.9),
                             squeeze=False, sharey=True)
    for ax, fam in zip(axes[0], fams):
        fam_runs = [r for r in runs if r.get("family") == fam and r.get("history")]
        require(fam_runs, f"F4: family {fam!r} has no history entries")
        epochs, stacks, view_types = {}, {}, set()
        for r in fam_runs:
            for h in r["history"]:
                e = h.get("epoch", h.get("step"))
                counts = h.get("counts") or h.get("views") or {}
                require(isinstance(counts, dict) and counts,
                        f"F4: history entry without view counts: {h}")
                view_types.update(counts)
                stacks.setdefault(e, {})
                for vt, n in counts.items():
                    stacks[e][vt] = stacks[e].get(vt, 0.0) + float(n) / len(fam_runs)
        view_types = sorted(view_types)
        xs = sorted(stacks)
        bottom = np.zeros(len(xs))
        for i, vt in enumerate(view_types):
            vals = np.array([stacks[e].get(vt, 0.0) for e in xs])
            ax.bar([str(e) for e in xs], vals, bottom=bottom, width=0.72,
                   color=PALETTE[i % len(PALETTE)], label=vt if fam == fams[0] else None)
            bottom += vals
        ax.set_xlabel("epoch")
        ax.set_title(fam, fontsize=9)
        ax.tick_params(axis="x", labelrotation=0, labelsize=7)
    axes[0][0].set_ylabel("allocated edits per root")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12),
               ncol=min(6, len(labels)), frameon=False)
    fig.tight_layout()
    savefig(fig, out_dir, "f4_allocation")


def f5_gradients(data_dir, out_dir, args):
    art = load_json(Path(data_dir) / "grad_similarity.json",
                    "F5 gradient similarity")
    labels = art.get("labels")
    matrix = art.get("matrix")
    require(isinstance(labels, list) and len(labels) >= 2 and
            isinstance(matrix, list) and len(matrix) == len(labels) and
            all(len(row) == len(labels) for row in matrix),
            "F5: grad_similarity.json must contain square 'matrix' and matching 'labels' "
            "(canonical/update/preserve/composition gradients)")
    m = np.asarray(matrix, dtype=float)
    require(np.isfinite(m).all(), "F5: grad_similarity.json matrix contains non-finite values")
    fig, ax = plt.subplots(figsize=(0.62 * len(labels) + 2.2, 0.62 * len(labels) + 1.4))
    im = ax.imshow(m, cmap="cividis", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7.5)
    ax.set_yticklabels(labels, fontsize=7.5)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if m[i, j] < 0.35 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("gradient cosine similarity", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    savefig(fig, out_dir, "f5_gradients")


def f6_length(data_dir, eval_dir, out_dir, args):
    p = Path(data_dir) / "length_extrapolation.json"
    art = None
    if p.exists():
        art = load_json(p, "F6 length extrapolation")
    if art is None:
        # fall back to ood eval JSONs that carry size metadata
        try:
            docs = load_eval_docs(eval_dir)
        except MissingDataError:
            docs = []
        pts = {}
        train_sizes = set()
        for d in docs:
            m = d.get("meta") or {}
            if m.get("bank_type") != "ood" or m.get("test_size") is None:
                continue
            method = m.get("method") or m.get("tag", "run")
            macro = macro_pct(d)
            require(macro is not None, f"F6: eval JSON without macro: {d['_path']}")
            pts.setdefault(method, []).append({"size": float(m["test_size"]), "macro": macro,
                                               "worst": worst_pct(d)})
            for ts in (m.get("train_sizes") or []):
                train_sizes.add(float(ts))
        require(pts, f"F6: neither {p} nor ood eval JSONs with meta.test_size exist "
                     f"(looked in {data_dir} and {eval_dir})")
        art = {"methods": pts, "train_sizes": sorted(train_sizes)}
    methods = art.get("methods")
    require(isinstance(methods, dict) and methods,
            f"F6: {p} has no non-empty 'methods' mapping")
    train_sizes = art.get("train_sizes") or []
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for i, (method, lst) in enumerate(sorted(methods.items())):
        lst = sorted(lst, key=lambda x: x["size"])
        xs = [q["size"] for q in lst]
        ys = [q["macro"] for q in lst]
        c = PALETTE[i % len(PALETTE)]
        ax.plot(xs, ys, "-o", color=c, markersize=3.5, linewidth=1.3, label=method)
        ws = [q.get("worst") for q in lst]
        if all(w is not None for w in ws):
            ax.plot(xs, ws, "--", color=c, linewidth=0.9, alpha=0.7)
    for ts in train_sizes:
        ax.axvline(ts, color="#999999", linewidth=0.8, linestyle=":")
    if train_sizes:
        ax.axvspan(0, max(train_sizes), color="#999999", alpha=0.06, linewidth=0,
                   zorder=0)
        ax.text(max(train_sizes), ax.get_ylim()[1], " train sizes", fontsize=7,
                color="#555555", va="top")
    ax.set_xscale("log")
    ax.set_xlabel("instance size n (log scale; test sizes beyond the shaded train range)")
    ax.set_ylabel("accuracy (%)  solid: macro, dashed: worst-family")
    ax.set_xlim(left=None)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.2),
              ncol=min(4, len(labels)), frameon=False)
    fig.tight_layout()
    savefig(fig, out_dir, "f6_length")


def f7_state_examples(data_dir, out_dir, args):
    art = load_json(Path(data_dir) / "state_examples.json",
                    "F7 state propagation examples")
    insts = art.get("instances") if isinstance(art, dict) else art
    require(isinstance(insts, list) and len(insts) >= 1,
            "F7: state_examples.json must list at least one instance "
            "(use exactly three for the paper)")
    insts = insts[:3]
    cmap = ListedColormap(["#EEEEEE", "#0072B2", "#D55E00"])
    fig, axes = plt.subplots(len(insts), 1, figsize=(5.2, 0.95 * len(insts) + 0.8))
    if len(insts) == 1:
        axes = [axes]
    for ax, inst in zip(axes, insts):
        changed = inst.get("changed_rows")
        pred_match = inst.get("pred_rows_match")
        n_rows = inst.get("n_rows")
        require(changed is not None and pred_match is not None and n_rows,
                f"F7: instance needs n_rows, changed_rows (gold mask) and "
                f"pred_rows_match (per-row predicted match): {inst.get('instance_id')}")
        require(len(pred_match) == n_rows,
                f"F7: pred_rows_match length != n_rows for {inst.get('instance_id')}")
        grid = np.zeros((2, n_rows), dtype=int)
        grid[0, list(changed)] = 1          # gold changed mask (blue)
        grid[1] = [2 if not m else 0 for m in pred_match]  # mismatch (orange)
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=2, aspect="auto",
                  interpolation="nearest")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["gold changed", "pred mismatch"], fontsize=7)
        ax.set_xticks([])
        ax.set_xlabel(f"{inst.get('instance_id', '?')} ({inst.get('family', '?')}, "
                      f"{n_rows} trace rows)", fontsize=7.5, labelpad=2)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    from matplotlib.patches import Patch
    handles = [Patch(color="#0072B2", label="row the edit changes (gold)"),
               Patch(color="#D55E00", label="row the prediction gets wrong")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout()
    savefig(fig, out_dir, "f7_state_examples")


def f8_error_transitions(eval_dir, out_dir, args):
    docs = load_eval_docs(eval_dir)
    cf = [d for d in docs if (d.get("meta") or {}).get("decode", "greedy") == "greedy"
          and any(r.get("parent_ok") is not None for r in d.get("results", []))]
    require(cf, f"F8: no eval JSON has results with parent_ok set (join with "
                f"--parent-eval when running eval_unified.py); looked in {eval_dir}")
    by_method = {}
    for d in cf:
        m = d["meta"]
        method = m.get("method") or m.get("tag", "run")
        by_method.setdefault(method, []).extend(rows_of(d))
    cats = ["correct", "recovered", "wrong update", "stale", "joint failure"]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    methods = sorted(by_method)
    bottom = np.zeros(len(methods))
    colors = {"correct": "#009E73", "recovered": "#56B4E9", "wrong update": "#D55E00",
              "stale": "#E69F00", "joint failure": "#CC79A7"}
    for cat in cats:
        vals = []
        for meth in methods:
            rows = by_method[meth]
            n = len(rows)
            if cat == "correct":
                c = sum(1 for r in rows if r["ok"] == 1 and r.get("parent_ok") == 1)
            elif cat == "recovered":
                c = sum(1 for r in rows if r["ok"] == 1 and r.get("parent_ok") == 0)
            elif cat == "wrong update":
                c = sum(1 for r in rows if r["ok"] == 0 and r.get("parent_ok") == 1
                        and r.get("changed") == 1)
            elif cat == "stale":
                c = sum(1 for r in rows if r["ok"] == 0 and r.get("parent_ok") == 1
                        and r.get("changed") == 0)
            else:  # joint failure
                c = sum(1 for r in rows if r["ok"] == 0 and r.get("parent_ok") == 0)
            vals.append(100.0 * c / n if n else 0.0)
        ax.bar(methods, vals, bottom=bottom, width=0.62, color=colors[cat], label=cat)
        bottom += np.array(vals)
    ax.set_ylabel("share of edited instances (%)")
    ax.set_ylim(0, max(100.0, float(bottom.max()) if len(bottom) else 100.0))
    ax.tick_params(axis="x", labelsize=7.5, labelrotation=15)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.2),
              ncol=len(labels), frameon=False, fontsize=7)
    fig.tight_layout()
    savefig(fig, out_dir, "f8_error_transitions")


def f9_composition(eval_dir, out_dir, args):
    docs = load_eval_docs(eval_dir)
    comp = [d for d in docs if (d.get("meta") or {}).get("bank_type") == "compose"
            and (d.get("meta") or {}).get("decode", "greedy") == "greedy"]
    require(comp, f"F9: no eval JSON with meta.bank_type == 'compose' in {eval_dir}")
    by_method = {}
    for d in comp:
        m = d["meta"]
        method = m.get("method") or m.get("tag", "run")
        for r in d.get("results", []):
            diff = r.get("difficulty")
            require(diff is not None,
                    f"F9: compose eval rows must carry 'difficulty' (edit count): {d['_path']}")
            by_method.setdefault(method, {}).setdefault(int(diff), []).append(r)
    edits = sorted({e for m in by_method.values() for e in m})
    require(all(1 <= e <= 4 for e in edits) and len(edits) >= 2,
            f"F9: expected edit counts within 1..4 across the compose bank, got {edits}")
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for i, (method, per_edit) in enumerate(sorted(by_method.items())):
        xs, ys, los, his = [], [], [], []
        stats = load_stats()
        for e in edits:
            rows = per_edit.get(e)
            if not rows:
                continue
            fams = {}
            for r in rows:
                fams.setdefault(r.get("family", "__all__"), []).append(r["ok"])
            accs = [sum(v) / len(v) for v in fams.values()]
            macro = 100.0 * sum(accs) / len(accs)
            ci = _ci_band(stats, rows, args.reps, args.seed)
            xs.append(e)
            ys.append(macro)
            los.append(ci[0])
            his.append(ci[1])
        c = PALETTE[i % len(PALETTE)]
        ax.errorbar(xs, ys, yerr=[np.array(ys) - np.array(los), np.array(his) - np.array(ys)],
                    fmt="-o", color=c, markersize=3.5, linewidth=1.3, capsize=2,
                    elinewidth=0.9, label=method)
    ax.set_xticks(edits)
    ax.set_xlabel("number of composed edits per instance")
    ax.set_ylabel("family-macro accuracy (%) with 95% CI")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.2),
              ncol=min(4, len(labels)), frameon=False)
    fig.tight_layout()
    savefig(fig, out_dir, "f9_composition")


def f10_cost_frontier(data_dir, eval_dir, out_dir, args):
    cost = load_json(Path(data_dir) / "cost.json", "F10 cost ledger")
    arms = cost.get("arms")
    require(isinstance(arms, dict) and arms,
            f"F10: {Path(data_dir) / 'cost.json'} has no 'arms' entries "
            "(run eval/cost_ledger.py first)")
    pts = []
    for arm, rec in arms.items():
        macro = rec.get("macro_pct")
        toks = (rec.get("costs") or {}).get("target_tokens")
        gpuh = (rec.get("costs") or {}).get("gpu_seconds")
        if macro is None or toks is None:
            continue
        pts.append((toks / 1e6, macro, arm, None if gpuh is None else gpuh / 3600.0))
    require(pts, "F10: no arm in cost.json has both target_tokens and a joined macro "
                 "accuracy; re-run cost_ledger.py with --eval-dir")
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    for i, (x, y, arm, gpuh) in enumerate(sorted(pts)):
        c = PALETTE[i % len(PALETTE)]
        ax.scatter([x], [y], s=34, color=c, marker="o", zorder=3, label=arm)
        if gpuh:
            ax.annotate(f"{gpuh:.1f} GPUh", (x, y), textcoords="offset points",
                        xytext=(4, -9), fontsize=6.5, color="#444444")
    front = [p for p in pts if not any(q[0] <= p[0] and q[1] >= p[1] and q is not p
                                       for q in pts)]
    front.sort()
    if len(front) > 1:
        ax.plot([p[0] for p in front], [p[1] for p in front], ":", color="#000000",
                linewidth=1.0, zorder=1, label="cost-accuracy frontier")
    ax.set_xscale("log")
    ax.set_xlabel("supervised target tokens (millions, log scale)")
    ax.set_ylabel("family-macro accuracy (%)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.24),
              ncol=min(4, len(labels)), frameon=False, fontsize=7)
    fig.tight_layout()
    savefig(fig, out_dir, "f10_cost_frontier")


FIGURES = {
    "F2": ("token budget vs accuracy scaling with clustered CIs",
           lambda ctx: f2_budget_scaling(ctx.eval_dir, ctx.out, ctx.args)),
    "F3": ("natural vs counterfactual Pareto frontier",
           lambda ctx: f3_pareto(ctx.eval_dir, ctx.out, ctx.args)),
    "F4": ("allocation evolution across epochs by view type and family",
           lambda ctx: f4_allocation(ctx.data_dir, ctx.out, ctx.args)),
    "F5": ("gradient cosine-similarity heatmap",
           lambda ctx: f5_gradients(ctx.data_dir, ctx.out, ctx.args)),
    "F6": ("length extrapolation beyond train sizes",
           lambda ctx: f6_length(ctx.data_dir, ctx.eval_dir, ctx.out, ctx.args)),
    "F7": ("dependency-aware state propagation examples",
           lambda ctx: f7_state_examples(ctx.data_dir, ctx.out, ctx.args)),
    "F8": ("error-transition stacked bars",
           lambda ctx: f8_error_transitions(ctx.eval_dir, ctx.out, ctx.args)),
    "F9": ("compositional generalization over 1-4 edits",
           lambda ctx: f9_composition(ctx.eval_dir, ctx.out, ctx.args)),
    "F10": ("cost-accuracy frontier",
            lambda ctx: f10_cost_frontier(ctx.data_dir, ctx.eval_dir, ctx.out, ctx.args)),
}


class Ctx:
    def __init__(self, args):
        self.args = args
        self.data_dir = args.data_dir
        self.eval_dir = args.eval_dir
        self.out = args.out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--eval-dir", default=str(DEFAULT_EVAL_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--figs", default=",".join(FIGURES),
                    help="comma-separated subset of " + ",".join(FIGURES))
    ap.add_argument("--reps", type=int, default=2000, help="bootstrap reps for CI bands")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--keep-going", action="store_true",
                    help="render the remaining figures after one fails")
    args = ap.parse_args(argv)

    setup_style()
    ctx = Ctx(args)
    want = [f.strip().upper() for f in args.figs.split(",") if f.strip()]
    unknown = [f for f in want if f not in FIGURES]
    if unknown:
        raise SystemExit(f"ERROR: unknown figure ids {unknown}; known: {list(FIGURES)}")
    failures = []
    for fid in want:
        desc, fn = FIGURES[fid]
        try:
            fn(ctx)
        except MissingDataError as e:
            msg = f"ERROR {fid} ({desc}): {e}"
            if args.keep_going:
                print(msg, flush=True)
                failures.append(msg)
            else:
                raise SystemExit(msg)
    if failures:
        raise SystemExit(f"{len(failures)} figure(s) failed on missing data:\n" +
                         "\n".join(failures))
    print(f"done: {len(want) - len(failures)} figures -> {args.out}")


if __name__ == "__main__":
    main()
