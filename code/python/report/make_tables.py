"""Build every LaTeX table of the TRACE-ALLOC paper from eval JSONs alone.

Reads the eval JSON directory written by eval/eval_unified.py (files named
evalunified_<tag>.json), an optional table spec, and an optional cost.json
from eval/cost_ledger.py, and writes T1..T8 as *.tex plus matching *.csv.

Hard rules enforced here:
  * every number comes from the JSONs - nothing is hand-editable;
  * missing cells print `--` and are listed on MISSING report lines;
  * every float puts \\caption ABOVE the tabular, is wrapped in
    \\resizebox{\\textwidth}{!}{...}, uses booktabs and cites nothing;
  * the harness FAILS LOUDLY (non-zero exit, explicit error) when the input
    directory contains no eval JSONs instead of inventing values.

Tables:
  T1 environments and data statistics
  T2 main multi-environment results (Natural, CF-ID, CF-OOD, Neutral,
     Multi-edit, Worst-family; per method mean +- std over seeds with the
     root-clustered 95% interval in the cell)
  T3 SCALER-style/RL and selection baselines
  T4 ablations (allocator, update loss, preserve loss, natural constraint,
     composition)
  T5 state-level update/preserve accuracy
  T6 budget scaling (roots and target tokens)
  T7 cost ledger
  T8 significance and non-inferiority (clustered bootstrap, exact McNemar
     with Holm correction, sign test, TOST at the prespecified margin)

Optional spec (--spec spec.json):
{
 "methods":  [{"label": "TRACE-ALLOC", "match": ["tracealloc"]}, ...],
 "t2_banks": {"Natural": "natural", "CF-ID": "cf", "CF-OOD": "ood",
              "Neutral": "neutral", "Multi-edit": "compose"},
 "worst_family_bank": "cf",
 "t3_methods": ["RL", "BoN", ...],
 "t4": [{"label": "w/o allocator", "match": ["no_alloc"]}, ...],
 "t6_budget_kind": "roots",
 "t8": {"baseline": "CORS", "banks": ["cf", "natural"], "margin": 2.0}
}
Without a spec, methods/banks are discovered from the JSON meta fields
(method, bank_type, seed, budget, ablation).
"""
import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATS_PATH = HERE.parent / "stats" / "stats.py"

DEFAULT_EVAL_DIR = HERE.parent.parent / "results" / "eval"
DEFAULT_OUT = HERE.parent.parent / "latex" / "tables"

T2_COLUMNS = ["Natural", "CF-ID", "CF-OOD", "Neutral", "Multi-edit", "Worst-family"]
DEFAULT_BANK_OF_COLUMN = {"Natural": "natural", "CF-ID": "cf", "CF-OOD": "ood",
                          "Neutral": "neutral", "Multi-edit": "compose"}


def load_stats():
    spec = importlib.util.spec_from_file_location("tracealloc_stats", str(STATS_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fmt(x, nd=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{nd}f}"


def mean_std(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    if len(vals) > 1:
        sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
    else:
        sd = None
    return m, sd


def cell(mean, sd, ci=None, nd=1):
    if mean is None:
        return "--"
    s = f"{mean:.{nd}f}"
    if sd is not None:
        s += f" $\\pm$ {sd:.{nd}f}"
    if ci is not None:
        s += f" [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"
    return s


def esc(s):
    return (str(s).replace("\\", r"\textbackslash{}").replace("%", r"\%")
            .replace("_", r"\_").replace("&", r"\&").replace("#", r"\#"))


def tex_table(caption, label, header, rows, colspec=None):
    """Caption ABOVE, resizebox, booktabs, no citations."""
    ncol = len(header)
    colspec = colspec or ("l" + "c" * (ncol - 1))
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\resizebox{\\textwidth}{!}{%",
             f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    lines += rows
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]
    return "\n".join(lines)


def csv_table(header, rows_cells):
    import csv
    import io
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows_cells:
        w.writerow(r)
    return buf.getvalue()


# --------------------------------------------------------------------------
# discovery
# --------------------------------------------------------------------------
def method_of(meta, tag):
    if meta.get("method"):
        return meta["method"]
    base = meta.get("adapter")
    name = Path(base).parent.name if base else None
    if not name or name in (".", ""):
        name = tag
    # strip bank/decode suffixes and seed
    name = re.sub(r"__.*$", "", str(name))
    name = re.sub(r"_s\d+$", "", name)
    return name or tag


def seed_of(meta, tag):
    if meta.get("seed") is not None:
        return int(meta["seed"])
    m = re.search(r"_s(\d+)", str(tag))
    return int(m.group(1)) if m else None


def bank_of(meta):
    return meta.get("bank_type") or meta.get("bank_name") or "unknown"


class Store:
    """cells[(method, bank, decode, budget)] -> {seed -> doc}"""

    def __init__(self, docs_by_seed, missing):
        self.cells = docs_by_seed
        self.missing = missing

    def methods(self):
        return sorted({k[0] for k in self.cells})

    def banks(self):
        return sorted({k[1] for k in self.cells})

    def docs(self, method, bank, decode="greedy", budget=None):
        """All seed docs for a (method, bank); [] when absent."""
        out = []
        for (m, b, d, bg), by_seed in self.cells.items():
            if m == method and b == bank and d == decode:
                if budget is None and bg is not None:
                    continue
                if budget is not None and bg != budget:
                    continue
                out.extend(by_seed.values())
        return out

    def budgets(self, method=None, kind=None):
        s = set()
        for (m, b, d, bg) in self.cells:
            if bg is not None and (method is None or m == method):
                s.add(bg)
        return sorted(s)


def discover(eval_dir, missing):
    d = Path(eval_dir)
    if not d.exists():
        raise SystemExit(f"ERROR: eval dir not found: {d} (run eval/eval_unified.py first)")
    paths = sorted(d.glob("evalunified_*.json")) or sorted(d.glob("*.json"))
    paths = [p for p in paths if p.stem != "cost"]
    if not paths:
        raise SystemExit(f"ERROR: no eval JSONs (evalunified_*.json) in {d} - refusing to "
                         "write tables from nothing")
    cells = {}
    for p in paths:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"WARN: skipping unreadable {p.name}: {e}", file=sys.stderr)
            continue
        if "results" not in doc or "meta" not in doc:
            continue
        meta = doc["meta"]
        tag = meta.get("tag") or p.stem
        method = method_of(meta, tag)
        bank = bank_of(meta)
        decode = meta.get("decode", "greedy")
        budget = meta.get("budget")
        if budget is not None:
            budget = (meta.get("budget_kind", "roots"), budget)
        seed = seed_of(meta, tag)
        doc["_path"] = str(p)
        doc["_seed"] = seed
        cells.setdefault((method, bank, decode, budget), {})[seed] = doc
    if not cells:
        raise SystemExit(f"ERROR: no eval JSON with meta+results in {d}")
    return Store(cells, missing)


def pooled_rows(docs, prefix_seed=True):
    """Concatenate result rows across seeds; when more than one seed is
    present, cluster and row keys are seed-prefixed so the seed x root pair
    is the resampling unit and pairing stays valid."""
    multi = prefix_seed and len({d["_seed"] for d in docs}) > 1
    rows = []
    for d in docs:
        s = d["_seed"]
        for r in d.get("results", []):
            rr = dict(r)
            if multi:
                rr["root_id"] = f"{s}:{r.get('root_id')}"
                for k in ("row_key", "record_id", "instance_id"):
                    if rr.get(k) is not None:
                        rr[k] = f"{s}:{rr[k]}"
            rr.setdefault("root_id", rr.get("row_key"))
            rows.append(rr)
    return rows


def macro_seeds(docs, stats, reps, seed, stat="macro_a"):
    """Per-seed metric values + pooled clustered CI."""
    vals = []
    for d in docs:
        ov = d.get("overall") or {}
        if stat == "macro_a":
            v = ov.get("macro")
        elif stat == "worst_family_a":
            v = ov.get("worst_family")
        else:
            v = ov.get("accuracy")
        if v is None:
            continue
        v = float(v)
        vals.append(v * 100.0 if v <= 1.0 else v)
    mean, sd = mean_std(vals)
    ci = None
    rows = pooled_rows(docs)
    if rows and mean is not None and reps > 0:
        try:
            b = stats.clustered_bootstrap(rows, None, key="root_id", reps=reps,
                                          stat=stat, seed=seed)
            ci = b["ci95"]
        except Exception as e:
            print(f"WARN: bootstrap failed ({stat}): {e}", file=sys.stderr)
    return mean, sd, ci, vals


def metric_seeds(docs, field, scale=100.0):
    vals = []
    for d in docs:
        v = (d.get("overall") or {}).get(field)
        if v is None:
            continue
        v = float(v)
        vals.append(v * scale if scale == 100.0 and v <= 1.0 else v)
    return mean_std(vals), vals


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def t1_data_stats(store, missing):
    header = ["Bank", "Type", "Instances", "Roots", "Families", "Envs", "Seeds"]
    rows, csv_rows = [], []
    seen = set()
    for (method, bank, decode, budget), by_seed in sorted(store.cells.items()):
        if decode != "greedy" or (bank, budget) in seen:
            continue
        seen.add((bank, budget))
        docs = list(by_seed.values())
        all_rows = [r for d in docs for r in d.get("results", [])]
        if not all_rows:
            continue
        n_inst = len({r.get("row_key") for r in all_rows})
        n_roots = len({r.get("root_id") for r in all_rows})
        fams = sorted({r.get("family") for r in all_rows if r.get("family")})
        envs = sorted({r.get("env") for r in all_rows if r.get("env")})
        budget_s = "" if budget is None else f" (budget {budget[1]} {budget[0]})"
        vals = [bank + budget_s, bank, n_inst, n_roots, len(fams), len(envs), len(by_seed)]
        csv_rows.append(vals)
        rows.append(" & ".join(str(v) for v in vals) + " \\\\")
        if len(by_seed) < 2:
            missing.append(f"T1 bank={bank} only {len(by_seed)} seed doc(s)")
    if not rows:
        missing.append("T1 no bank statistics available")
    return ("Environments and evaluation bank statistics, measured on the "
            "decoded rows themselves: instance and root counts, family and env "
            "counts and the number of seeds evaluated.",
            "tab:tracealloc-data", header, rows, csv_rows, None)


def t2_main(store, stats, spec, args, missing, which="t2"):
    bank_of_col = dict(DEFAULT_BANK_OF_COLUMN)
    bank_of_col.update(spec.get("t2_banks") or {})
    wf_bank = spec.get("worst_family_bank", "cf")
    methods = spec_methods(store, spec, which)
    header = ["Method"] + T2_COLUMNS
    rows, csv_rows = [], []
    for label, matcher in methods:
        meth = resolve_method(store, matcher, label, missing, which)
        csv_vals = [label]
        tex_vals = [esc(label)]
        for col in T2_COLUMNS:
            if col == "Worst-family":
                docs = store.docs(meth, bank_of_col.get("CF-ID", "cf")) or \
                    store.docs(meth, wf_bank) or store.docs(meth, "compose")
                mean, sd, ci, _ = macro_seeds(docs, stats, args.reps, args.seed,
                                              stat="worst_family_a") if docs else (None, None, None, [])
            else:
                bank = bank_of_col.get(col)
                docs = store.docs(meth, bank)
                if not docs and bank == "compose":
                    docs = store.docs(meth, "cf2")
                mean, sd, ci, _ = macro_seeds(docs, stats, args.reps, args.seed) if docs else (None, None, None, [])
            if mean is None:
                missing.append(f"{which.upper()} method={label} column={col} reason=no eval JSON")
            c = cell(mean, sd, ci)
            tex_vals.append(c)
            csv_vals.append(c.replace(" $\\pm$ ", "+-").replace("[", "").replace("]", ""))
        rows.append(" & ".join(tex_vals) + " \\\\")
        csv_rows.append(csv_vals)
    if not methods:
        missing.append(f"{which.upper()} no methods discovered/specified")
    caption = ("Main results, family-macro accuracy in percent, single greedy decode. "
               "Each cell is the mean $\\pm$ std over seeds with the root-clustered "
               "bootstrap 95\\% interval in brackets. Worst-family is the minimum "
               "per-family accuracy on the CF-ID bank. Parse failures and truncated "
               "decodes stay in the denominator.")
    if which == "t3":
        caption = ("SCALER-style RL and selection baselines under the identical "
                   "harness, family-macro accuracy in percent, single greedy decode, "
                   "mean $\\pm$ std over seeds with the root-clustered bootstrap 95\\% "
                   "interval in brackets.")
    return (caption, f"tab:tracealloc-{'main' if which == 't2' else 'baselines'}",
            header, rows, csv_rows, None)


def spec_methods(store, spec, which):
    if which == "t2":
        if spec.get("methods"):
            return [(m["label"], m.get("match") or [m["label"]]) for m in spec["methods"]]
        return [(m, [m]) for m in store.methods()]
    if which == "t3":
        names = spec.get("t3_methods") or []
        return [(n, [n]) for n in names]
    return []


def resolve_method(store, matchers, label, missing, which):
    for m in store.methods():
        for pat in matchers:
            if pat == m or pat.lower() in m.lower():
                return m
    missing.append(f"{which.upper()} method={label} reason=no eval JSON matches {matchers}")
    return matchers[0]


def t4_ablations(store, stats, spec, args, missing):
    entries = spec.get("t4") or []
    auto = []
    if not entries:
        for (m, b, d, bg), by_seed in store.cells.items():
            if any(x in m.lower() for x in ("no_", "wo_", "abl", "without")):
                auto.append({"label": m, "match": [m]})
        for (m, b, d, bg), by_seed in store.cells.items():
            for doc in by_seed.values():
                ab = (doc.get("meta") or {}).get("ablation")
                if ab and {"label": ab, "match": [m]} not in auto:
                    auto.append({"label": ab, "match": [m]})
        entries = auto
    header = ["Variant", "CF-ID macro", "Natural macro", "Worst-family (CF-ID)"]
    rows, csv_rows = [], []
    for e in entries:
        label = e["label"] if isinstance(e, dict) else e
        matcher = e.get("match", [label]) if isinstance(e, dict) else [label]
        meth = resolve_method(store, matcher, label, missing, "t4")
        vals = [esc(label)]
        csv_vals = [label]
        for bank, stat in (("cf", "macro_a"), ("natural", "macro_a"), ("cf", "worst_family_a")):
            docs = store.docs(meth, bank)
            mean, sd, ci, _ = macro_seeds(docs, stats, args.reps, args.seed, stat=stat) \
                if docs else (None, None, None, [])
            if mean is None:
                missing.append(f"T4 variant={label} bank={bank} stat={stat} reason=no eval JSON")
            c = cell(mean, sd, ci)
            vals.append(c)
            csv_vals.append(c.replace(" $\\pm$ ", "+-"))
        rows.append(" & ".join(vals) + " \\\\")
        csv_rows.append(csv_vals)
    if not entries:
        missing.append("T4 no ablation variants discovered (spec 't4' or meta.ablation)")
    return ("Ablations of the TRACE-ALLOC components (allocator, update loss, "
            "preserve loss, natural constraint, composition), family-macro accuracy "
            "in percent, single greedy decode, mean $\\pm$ std over seeds with the "
            "root-clustered bootstrap 95\\% interval.",
            "tab:tracealloc-ablations", header, rows, csv_rows, None)


def t5_state(store, spec, missing):
    header = ["Method", "Bank", "Changed-state acc", "Unchanged-state acc",
              "Invalid-trace rate", "State rows"]
    rows, csv_rows = [], []
    found = False
    for meth in store.methods():
        for bank in store.banks():
            docs = store.docs(meth, bank)
            if not docs:
                continue
            st = [d["overall"].get("changed_state_accuracy") for d in docs if d.get("overall")]
            if all(v is None for v in st):
                continue
            found = True
            (ch_m, ch_sd), _ = metric_seeds(docs, "changed_state_accuracy")
            (un_m, un_sd), _ = metric_seeds(docs, "unchanged_state_accuracy")
            (iv_m, iv_sd), _ = metric_seeds(docs, "invalid_trace_rate")
            state_n = sum((d["overall"].get("state_n") or 0) for d in docs if d.get("overall"))
            vals = [esc(meth), esc(bank),
                    cell(ch_m, ch_sd), cell(un_m, un_sd), cell(iv_m, iv_sd),
                    str(state_n)]
            rows.append(" & ".join(vals) + " \\\\")
            csv_rows.append([meth, bank, fmt(ch_m), fmt(un_m), fmt(iv_m), state_n])
    if not found:
        missing.append("T5 no eval JSON carries state-level metrics "
                       "(banks need gold trace_rows in the labels)")
    return ("State-level trace accuracy in percent: exact row match between the "
            "predicted work rows and the solver rows, restricted to the rows the "
            "edit changes (update accuracy) and the rows it must preserve "
            "(preserve accuracy). Invalid-trace is the rate of unparsable or "
            "row-count-mismatched predictions, counted as failures.",
            "tab:tracealloc-state", header, rows, csv_rows, None)


def t6_budget(store, stats, spec, args, missing):
    kind = spec.get("t6_budget_kind", "roots")
    budgets = sorted({bg for bg in store.budgets() if bg[0] == kind})
    methods = store.methods()
    if not budgets:
        missing.append(f"T6 no eval JSON carries meta.budget of kind {kind!r}")
    header = ["Method"] + [f"{b[1]} {b[0]}" for b in budgets]
    rows, csv_rows = [], []
    for meth in methods:
        vals = [esc(meth)]
        csv_vals = [meth]
        for b in budgets:
            docs = []
            for (m, bk, d, bg), by_seed in store.cells.items():
                if m == meth and bg == b and d == "greedy":
                    docs.extend(by_seed.values())
            mean, sd, ci, _ = macro_seeds(docs, stats, args.reps, args.seed) if docs else (None, None, None, [])
            if mean is None:
                missing.append(f"T6 method={meth} budget={b} reason=no eval JSON")
            vals.append(cell(mean, sd, ci))
            csv_vals.append(fmt(mean))
        rows.append(" & ".join(vals) + " \\\\")
        csv_rows.append(csv_vals)
    return (f"Budget scaling, family-macro accuracy in percent versus the "
            f"training budget in {kind}, mean $\\pm$ std over seeds with the "
            "root-clustered bootstrap 95\\% interval.",
            "tab:tracealloc-budget", header, rows, csv_rows, None)


def t7_cost(cost_path, missing):
    header = ["Arm", "Target tok (M)", "Prompt tok (M)", "Opt steps", "GPU h",
              "Wall h", "Solver calls", "Rejected edits", "Eval decodes",
              "Macro \\%", "Acc/Mtok", "Acc/GPUh"]
    rows, csv_rows = [], []
    if not cost_path or not Path(cost_path).exists():
        missing.append(f"T7 cost.json not found at {cost_path} (run eval/cost_ledger.py)")
        return ("Full cost accounting per arm: supervised target and prompt tokens, "
                "optimizer steps, GPU-hours, wall-clock, solver calls, rejected "
                "candidate edits and evaluation decodes, plus accuracy per million "
                "target tokens and per GPU-hour.",
                "tab:tracealloc-cost", header, rows, csv_rows, None)
    cost = json.loads(Path(cost_path).read_text(encoding="utf-8"))
    for arm, rec in sorted(cost.get("arms", {}).items()):
        c = rec.get("costs") or {}
        d = rec.get("derived") or {}

        def M(x):
            return None if x is None else x / 1e6

        def H(x):
            return None if x is None else x / 3600.0
        vals = [esc(arm), fmt(M(c.get("target_tokens")), 2), fmt(M(c.get("prompt_tokens")), 2),
                fmt(c.get("optimizer_steps"), 0), fmt(H(c.get("gpu_seconds")), 2),
                fmt(H(c.get("wall_seconds")), 2), fmt(c.get("solver_calls"), 0),
                fmt(c.get("rejected_edits"), 0), fmt(c.get("eval_decodes"), 0),
                fmt(rec.get("macro_pct")), fmt(d.get("accuracy_per_million_target_tokens"), 2),
                fmt(d.get("accuracy_per_gpu_hour"), 2)]
        rows.append(" & ".join(vals) + " \\\\")
        csv_rows.append([arm] + vals[1:])
        for f, v in list(c.items()):
            if v is None:
                missing.append(f"T7 arm={arm} field={f} reason=absent from run artifact")
    return ("Full cost accounting per arm: supervised target and prompt tokens, "
            "optimizer steps, GPU-hours, wall-clock, solver calls, rejected "
            "candidate edits and evaluation decodes, plus accuracy per million "
            "target tokens and per GPU-hour.",
            "tab:tracealloc-cost", header, rows, csv_rows, None)


def t8_significance(store, stats, spec, args, missing):
    conf = spec.get("t8") or {}
    margin = conf.get("margin", args.margin)
    banks = conf.get("banks") or ["cf", "natural"]
    methods = store.methods()
    baseline = conf.get("baseline")
    pairs = conf.get("pairs")
    if not pairs:
        if baseline is None:
            if len(methods) >= 2:
                baseline = methods[0]
                missing.append(f"T8 no baseline specified; using {baseline!r}")
            else:
                missing.append("T8 needs at least two methods or spec.t8.pairs")
                pairs = []
        if baseline is not None and not pairs:
            meth_b = resolve_method(store, [baseline], baseline, missing, "t8")
            pairs = [[baseline, m] for m in methods if m != meth_b]
    header = ["A (ref)", "B", "Bank", r"$\Delta$ macro", "95\\% CI",
              "McNemar p", "Holm p", "Sign p", "TOST lower95",
              f"NI @ {margin:g}"]
    recs = []
    for pair in pairs:
        a_label, b_label = pair[0], pair[1]
        a_m = resolve_method(store, [a_label], a_label, missing, "t8")
        b_m = resolve_method(store, [b_label], b_label, missing, "t8")
        for bank in banks:
            da, db = store.docs(a_m, bank), store.docs(b_m, bank)
            if not da or not db:
                missing.append(f"T8 pair=({a_label},{b_label}) bank={bank} reason=missing eval JSON")
                continue
            ra, rb = pooled_rows(da), pooled_rows(db)
            try:
                boot = stats.clustered_bootstrap(ra, rb, key="root_id", reps=args.reps,
                                                 stat="macro_diff", seed=args.seed)
                mc = stats.mcnemar_paired(ra, rb)
                sg = stats.paired_sign_test(ra, rb)
                tost_r = stats.tost(ra, rb, margin=margin, reps=args.reps,
                                    seed=args.seed, key="root_id")
            except Exception as e:
                missing.append(f"T8 pair=({a_label},{b_label}) bank={bank} reason=stats error: {e}")
                continue
            recs.append({"a": a_label, "b": b_label, "bank": bank,
                         "delta": boot["point"], "ci": boot["ci95"],
                         "p_mc": mc["p"], "p_sign": sg["p"],
                         "lower95": tost_r["lower95"], "ni": tost_r["noninferior"],
                         "n01": mc["n01"], "n10": mc["n10"]})
    if recs:
        adj = stats.holm([r["p_mc"] for r in recs])
        for r, a in zip(recs, adj):
            r["p_holm"] = a
    rows, csv_rows = [], []
    for r in recs:
        vals = [esc(r["a"]), esc(r["b"]), esc(r["bank"]), fmt(r["delta"], 2),
                f"[{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]",
                f"{r['p_mc']:.4f}", f"{r['p_holm']:.4f}", f"{r['p_sign']:.4f}",
                fmt(r["lower95"], 2), "yes" if r["ni"] else "no"]
        rows.append(" & ".join(vals) + " \\\\")
        csv_rows.append([r["a"], r["b"], r["bank"], round(r["delta"], 2),
                         round(r["ci"][0], 2), round(r["ci"][1], 2),
                         round(r["p_mc"], 4), round(r["p_holm"], 4),
                         round(r["p_sign"], 4), round(r["lower95"], 2),
                         int(r["ni"]), r["n01"], r["n10"]])
    if not recs:
        missing.append("T8 no comparison could be computed")
    return (f"Significance and prespecified non-inferiority. $\\Delta$ macro is "
            f"B minus A in percentage points with the root-clustered bootstrap 95\\% "
            f"interval; McNemar is the exact paired test on discordant instances, "
            f"Holm p is the Holm step-down adjustment over this table; TOST lower95 "
            f"is the one-sided 95\\% lower bound of the clustered bootstrap "
            f"distribution and NI is the non-inferiority decision at the "
            f"prespecified margin of {margin:g} points.",
            "tab:tracealloc-significance", header, rows, csv_rows, None)


# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-dir", default=str(DEFAULT_EVAL_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--spec", default=None)
    ap.add_argument("--cost", default=None)
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    stats = load_stats()
    spec = {}
    if args.spec:
        p = Path(args.spec)
        if not p.exists():
            raise SystemExit(f"ERROR: spec not found: {p}")
        spec = json.loads(p.read_text(encoding="utf-8"))
    cost_path = args.cost
    if cost_path is None:
        for cand in (Path(args.eval_dir) / "cost.json",
                     Path(args.eval_dir).parent / "cost.json"):
            if cand.exists():
                cost_path = str(cand)
                break

    missing = []
    store = discover(args.eval_dir, missing)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tables = []
    tables.append(("t1_data",) + t1_data_stats(store, missing))
    tables.append(("t2_main",) + t2_main(store, stats, spec, args, missing, "t2"))
    tables.append(("t3_baselines",) + t2_main(store, stats, spec, args, missing, "t3"))
    tables.append(("t4_ablations",) + t4_ablations(store, stats, spec, args, missing))
    tables.append(("t5_state",) + t5_state(store, spec, missing))
    tables.append(("t6_budget",) + t6_budget(store, stats, spec, args, missing))
    tables.append(("t7_cost",) + t7_cost(cost_path, missing))
    tables.append(("t8_significance",) + t8_significance(store, stats, spec, args, missing))

    for (name, caption, label, header, rows, csv_rows, colspec) in tables:
        (out / f"{name}.tex").write_text(
            tex_table(caption, label, header, rows, colspec), encoding="utf-8", newline="\n")
        (out / f"{name}.csv").write_text(csv_table(header, csv_rows), encoding="utf-8", newline="\n")
        print(f"wrote {out / (name + '.tex')} ({len(rows)} rows)")
    print(f"MISSING: {len(missing)} cells/inputs:")
    for m in missing:
        print(f"MISSING {m}")


if __name__ == "__main__":
    main()
