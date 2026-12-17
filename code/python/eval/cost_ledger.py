"""Cost ledger: full cost accounting per arm, as demanded by the reviewer.

Collects from run artifacts (JSON files written by the training/eval agents):
  * supervised target tokens per arm
  * prompt tokens
  * optimizer steps
  * GPU-seconds
  * wall-clock seconds
  * solver calls
  * rejected candidate edits
  * evaluation decodes
and writes ONE cost.json.  Derived efficiency numbers:
  * accuracy_per_million_target_tokens = macro% / (target_tokens / 1e6)
  * accuracy_per_gpu_hour              = macro% / (gpu_seconds / 3600)

Accuracy is joined from eval_unified JSONs (--eval-dir scan or explicit
--arm-eval name=path).  Nothing is ever invented: a field that no artifact
provides stays null and is listed under "missing".

Run artifact schema (lenient; keys may sit at top level or under a
"cost"/"ledger"/"train"/"stats" sub-dict; a "seeds" list of such dicts is
summed):
  target_tokens | n_target_tokens | supervised_target_tokens
  prompt_tokens | n_prompt_tokens
  optimizer_steps | steps | opt_steps
  gpu_seconds | gpu_secs | gpu_time_s | gpu_time_seconds
  wall_seconds | wall_time_s | wall_clock_seconds | elapsed_seconds
  solver_calls | n_solver_calls | solver_queries
  rejected_edits | rejected_candidate_edits | rejected_candidates
  eval_decodes | n_eval_decodes | eval_generations

Usage:
  python cost_ledger.py --runs-dir ../run --eval-dir ./out --out cost.json
  python cost_ledger.py --arm tracealloc_s17=/path/run.json --arm cors_s17=... \
      --eval-dir ./out --out cost.json
"""
import argparse
import json
from pathlib import Path

COST_FIELDS = {
    "target_tokens": ("target_tokens", "n_target_tokens", "supervised_target_tokens",
                      "total_target_tokens"),
    "prompt_tokens": ("prompt_tokens", "n_prompt_tokens", "total_prompt_tokens"),
    "optimizer_steps": ("optimizer_steps", "steps", "opt_steps", "n_steps"),
    "gpu_seconds": ("gpu_seconds", "gpu_secs", "gpu_time_s", "gpu_time_seconds"),
    "wall_seconds": ("wall_seconds", "wall_time_s", "wall_clock_seconds",
                     "elapsed_seconds"),
    "solver_calls": ("solver_calls", "n_solver_calls", "solver_queries"),
    "rejected_edits": ("rejected_edits", "rejected_candidate_edits",
                       "n_rejected_edits", "rejected_candidates"),
    "eval_decodes": ("eval_decodes", "n_eval_decodes", "eval_generations"),
}
SUBDICTS = (None, "cost", "ledger", "train", "stats", "accounting")


def _collect_from_obj(obj, field):
    for sub in SUBDICTS:
        d = obj if sub is None else obj.get(sub)
        if not isinstance(d, dict):
            continue
        for alias in COST_FIELDS[field]:
            if alias in d and isinstance(d[alias], (int, float)):
                return d[alias]
    return None


def extract_costs(artifact):
    """Sum cost fields over the artifact body and an optional "seeds" list."""
    totals = {}
    sources = [artifact]
    seeds = artifact.get("seeds")
    if isinstance(seeds, list):
        sources = [s for s in seeds if isinstance(s, dict)]
    for field in COST_FIELDS:
        vals = []
        for src in sources:
            v = _collect_from_obj(src, field)
            if v is not None:
                vals.append(v)
        totals[field] = sum(vals) if vals else None
    return totals


def load_artifact(path):
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"ERROR: run artifact not found: {p}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise SystemExit(f"ERROR: run artifact is not a JSON object: {p}")
    return doc


def arm_name_of(doc, path):
    for k in ("arm", "name", "tag", "run"):
        if isinstance(doc.get(k), str):
            return doc[k]
    return Path(path).stem


def load_eval_index(eval_dir):
    """Map candidate match strings -> eval JSON doc (evalunified_*.json)."""
    index = {}
    d = Path(eval_dir) if eval_dir else None
    if d and d.exists():
        for p in sorted(d.glob("evalunified_*.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            meta = doc.get("meta") or {}
            for key in filter(None, {meta.get("tag"), meta.get("adapter"),
                                     Path(str(meta.get("adapter", ""))).parent.name if meta.get("adapter") else None,
                                     p.stem.replace("evalunified_", "")}):
                index.setdefault(key, []).append(doc)
    return index


def macro_of(doc):
    """Family-macro accuracy in percent from an eval_unified JSON."""
    ov = doc.get("overall") or {}
    if ov.get("macro") is not None:
        m = float(ov["macro"])
        return m * 100.0 if m <= 1.0 else m
    pf = doc.get("per_family") or {}
    accs = [v["accuracy"] for v in pf.values() if v.get("n") and v.get("accuracy") is not None]
    if accs:
        return 100.0 * sum(accs) / len(accs)
    return None


def find_eval(arm, index, explicit=None):
    if explicit:
        return load_artifact(explicit)
    docs = index.get(arm)
    if not docs:
        docs = [d for k, v in index.items() for d in v if arm in str(k)]
    if not docs:
        return None
    # prefer greedy decode when several banks/decodes exist
    greedy = [d for d in docs if (d.get("meta") or {}).get("decode") == "greedy"]
    return (greedy or docs)[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=PATH",
                    help="explicit arm -> run artifact (repeatable)")
    ap.add_argument("--runs-dir", default=None,
                    help="directory of run artifact JSONs (all *.json scanned)")
    ap.add_argument("--eval-dir", default=None, help="directory of evalunified_*.json")
    ap.add_argument("--arm-eval", action="append", default=[], metavar="NAME=PATH",
                    help="explicit arm -> eval JSON (repeatable)")
    ap.add_argument("--out", default="cost.json")
    args = ap.parse_args(argv)

    artifacts = {}
    for spec in args.arm:
        if "=" not in spec:
            raise SystemExit(f"ERROR: --arm expects NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        artifacts[name] = load_artifact(path)
    if args.runs_dir:
        d = Path(args.runs_dir)
        if not d.exists():
            raise SystemExit(f"ERROR: --runs-dir not found: {d}")
        for p in sorted(d.glob("*.json")):
            doc = load_artifact(p)
            artifacts.setdefault(arm_name_of(doc, p), doc)
    if not artifacts:
        raise SystemExit("ERROR: no run artifacts given (use --arm and/or --runs-dir)")

    eval_index = load_eval_index(args.eval_dir)
    explicit_evals = {}
    for spec in args.arm_eval:
        name, path = spec.split("=", 1)
        explicit_evals[name] = path

    arms, missing = {}, []
    for name, doc in sorted(artifacts.items()):
        costs = extract_costs(doc)
        ev = find_eval(name, eval_index, explicit_evals.get(name))
        macro = macro_of(ev) if ev else None
        eval_decodes = costs["eval_decodes"]
        if eval_decodes is None and ev:
            m = ev.get("meta") or {}
            eval_decodes = m.get("eval_decodes") or (len(ev.get("results", [])) or None)
        costs["eval_decodes"] = eval_decodes
        derived = {}
        if macro is not None and costs["target_tokens"]:
            derived["accuracy_per_million_target_tokens"] = macro / (costs["target_tokens"] / 1e6)
        else:
            derived["accuracy_per_million_target_tokens"] = None
        if macro is not None and costs["gpu_seconds"]:
            derived["accuracy_per_gpu_hour"] = macro / (costs["gpu_seconds"] / 3600.0)
        else:
            derived["accuracy_per_gpu_hour"] = None
        for f, v in costs.items():
            if v is None:
                missing.append(f"{name}.{f}")
        if macro is None:
            missing.append(f"{name}.macro(no matching eval JSON)")
        arms[name] = {"artifact": doc.get("artifact") or str(doc.get("_source", "")),
                      "costs": costs, "macro_pct": macro, "derived": derived,
                      "eval_meta": (ev.get("meta") if ev else None)}
    out = {"arms": arms, "missing": missing,
           "meta": {"eval_dir": args.eval_dir, "runs_dir": args.runs_dir,
                    "units": {"target_tokens": "tokens", "prompt_tokens": "tokens",
                              "optimizer_steps": "steps", "gpu_seconds": "s",
                              "wall_seconds": "s", "solver_calls": "calls",
                              "rejected_edits": "candidates", "eval_decodes": "decodes",
                              "macro_pct": "percent"}}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({a: {"costs": v["costs"], "macro_pct": v["macro_pct"],
                          "derived": v["derived"]} for a, v in arms.items()}, indent=2))
    print(f"MISSING: {len(missing)} fields: {missing}" if missing else "MISSING: none")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
