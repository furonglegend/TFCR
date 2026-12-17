"""Unified evaluation harness for TRACE-ALLOC.

ONE entry point for every number in the paper.  It evaluates an adapter (or
the unadapted base model) on any bank directory and writes ONE JSON per
(adapter, bank, tag).  The primary metric is a SINGLE GREEDY DECODE
(--decode greedy); the K-view consensus decode (--decode consensus) is
reported separately, never mixed into the primary column.

Bank contract (produced by the data agent):
  <bank>/roots.blind.jsonl    records with `messages`, NO gold answer
  <bank>/roots.labels.jsonl   row key -> `answer` (key may be `instance_id`
                              or `record_id`; both are accepted).  Label rows
                              may additionally carry gold trace fields
                              (`trace_rows`, `changed_rows`, `unchanged_rows`).
  <bank>/parents.labels.jsonl (edit banks) parent row key -> parent answer

Record contract keys (new banks): env, family, split, root_id, instance_id,
parent_id, view_type, operator, difficulty, messages, target_text, answer,
parent_answer, answer_map, trace_rows, changed_rows, unchanged_rows,
solver_calls, generation_seed, content_hash.  OLD banks (cf_dev etc.) only
have record_id / parent_record_id / family / messages / n; they are supported
through fallbacks so numbers stay comparable with the published cf_eval.py
and orbit_eval_v2.py JSONs.

Env registry (--env-module, a .py path): optional module providing
family-aware answer equality (answer equivalence classes: any optimal
subset/path/operation sequence counts as correct when the env says so) and
consensus-view helpers.  Recognised names, looked up first in
``ENVS[<record env>]`` (dict or object attributes) and then at module level:
  equals(family, a, b) -> bool                       (default: JSON equality)
  parse_answer(text) -> value                        (default: orbit_eval_v2)
  parse_work(text) -> list | None                    (default: "work" JSON)
  inverse_answer_map(family, view_type, answer_map, value) -> value
  vote(family, values, identity) -> value            (default: orbit_eval_v2)
  make_views(record, k, rng) -> [(view_name, messages, answer_map)]
When no env module is given, defaults reproduce the OLD published behaviour
exactly (parse_answer / same from orbit_eval_v2.py).

Decoding is bit-compatible with cf_eval.py: left padding, chat template with
add_generation_prompt, do_sample=False, pad_token_id=eos, batched generate.

Heavy imports (torch/transformers/peft) are lazy so the summarisation code
can be imported and unit-tested on CPU-only machines.
"""
import argparse
import hashlib
import importlib.util
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

DEFAULT_BASE = "/home/fr/scaler-aij/research_next_20261201_staging/models/Qwen2.5-7B-Instruct"
BANK_TYPES = ("cf", "neutral", "cf2", "natural", "ood", "compose")
TEXT_CHARS = 600


# --------------------------------------------------------------------------
# parsing (copied from orbit_eval_v2.py so old and new results stay
# comparable; do not "improve" these functions)
# --------------------------------------------------------------------------
def parse_answer(text):
    idx = text.rfind('"answer"')
    if idx >= 0:
        tail = text[idx + len('"answer"'):]
        m = re.search(r':\s*', tail)
        if m:
            start = idx + len('"answer"') + m.end()
            dec = json.JSONDecoder()
            try:
                value, _ = dec.raw_decode(text[start:].lstrip())
                return value
            except Exception:
                pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if "answer" in obj:
                return obj["answer"]
        except Exception:
            pass
    m = re.search(r"-?\d+", text)
    return int(m.group(0)) if m else None


def parse_work_default(text):
    """Extract the `work` rows (list of lists) from a generated completion."""
    idx = text.find('"work"')
    if idx >= 0:
        m = re.search(r':\s*', text[idx + len('"work"'):])
        if m:
            start = idx + len('"work"') + m.end()
            try:
                val, _ = json.JSONDecoder().raw_decode(text[start:].lstrip())
                if isinstance(val, list):
                    return val
            except Exception:
                pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("work"), list):
                return obj["work"]
        except Exception:
            pass
    return None


def _norm(v):
    if isinstance(v, tuple):
        return [_norm(x) for x in v]
    if isinstance(v, list):
        return [_norm(x) for x in v]
    return v


def same_default(family, a, b):
    """Default family-aware equality: exact JSON equality.

    This matches the old orbit_eval_v2.same() on JSON-decoded values: for
    every family except the social-network one the old code was `a == b`, and
    the list type guard there is equivalent to `==` on JSON values.  Env
    registries override this with equivalence-class aware comparisons.
    """
    return _norm(a) == _norm(b)


def vote_default(family, values, identity=None):
    """Majority vote with identity tie-break (same semantics as orbit_eval_v2)."""
    clean = [v for v in values if v is not None]

    def key(v):
        return tuple(v) if isinstance(v, list) else v

    counter = Counter(key(v) for v in clean)
    if not counter:
        return identity, 0, 0
    top = max(counter.values())
    winners = [k for k, c in counter.items() if c == top]
    if identity is not None and key(identity) in winners:
        best = key(identity)
    else:
        best = winners[0]
    out = list(best) if isinstance(best, tuple) else best
    return out, top, len(clean)


def inverse_answer_map_default(family, view_type, answer_map, value):
    """Best-effort default inverse for canonical answer maps.

    Env registries SHOULD provide `inverse_answer_map`; this default covers
    identity views and the two simplest map shapes produced by the data agent
    ({"op": "scale", "factor": s} and {"op": "relabel"/"perm_map", "map":
    {new: old}}).  Anything unmappable returns None, which the vote skips.
    """
    if value is None:
        return None
    if view_type in (None, "", "identity", "canonical"):
        return value
    if answer_map is None or answer_map == {} or answer_map == {"op": "identity"}:
        return value
    if isinstance(answer_map, dict):
        op = answer_map.get("op") or answer_map.get("type")
        if op in (None, "identity"):
            return value
        if op == "scale":
            s = answer_map.get("factor", answer_map.get("scale"))
            if isinstance(value, (int, float)) and not isinstance(value, bool) and s:
                q, r = divmod(value, s)
                return q if r == 0 else None
            return None
        if op in ("relabel", "perm_map", "label_map"):
            m = answer_map.get("map") or answer_map.get("inv") or {}
            m = {json.loads(k) if isinstance(k, str) else k: v for k, v in m.items()} \
                if answer_map.get("json_keys") else m
            if isinstance(value, list):
                if answer_map.get("count_prefix") and value and isinstance(value[0], int):
                    return [len(value) - 1] + [m.get(v, v) for v in value[1:]]
                return [m.get(v, v) for v in value]
            return m.get(value, value)
    return None


# --------------------------------------------------------------------------
# env registry loading
# --------------------------------------------------------------------------
class EnvRegistry:
    """Resolves env-specific callables with safe defaults."""

    HOOKS = ("equals", "parse_answer", "parse_work", "inverse_answer_map",
             "vote", "make_views")

    def __init__(self, module=None):
        self.module = module
        self.envs = getattr(module, "ENVS", None) if module else None
        self._missing_warned = set()

    def _lookup(self, env, name):
        if self.module is None:
            return None
        if self.envs and env in self.envs:
            spec = self.envs[env]
            fn = spec.get(name) if isinstance(spec, dict) else getattr(spec, name, None)
            if callable(fn):
                return fn
        fn = getattr(self.module, name, None)
        return fn if callable(fn) else None

    def equals(self, env, family, a, b):
        fn = self._lookup(env, "equals")
        if fn is None:
            return same_default(family, a, b)
        try:
            return bool(fn(family, a, b))
        except Exception:
            return False

    def parse_answer(self, env, text):
        fn = self._lookup(env, "parse_answer")
        return fn(text) if fn else parse_answer(text)

    def parse_work(self, env, text):
        fn = self._lookup(env, "parse_work")
        return fn(text) if fn else parse_work_default(text)

    def inverse_answer_map(self, env, family, view_type, answer_map, value):
        fn = self._lookup(env, "inverse_answer_map")
        if fn is None:
            return inverse_answer_map_default(family, view_type, answer_map, value)
        try:
            return fn(family, view_type, answer_map, value)
        except Exception:
            return None

    def vote(self, env, family, values, identity):
        fn = self._lookup(env, "vote")
        if fn is None:
            maj, cnt, valid = vote_default(family, values, identity)
            return maj, cnt, valid
        maj = fn(family, values, identity)
        return maj, None, None

    def make_views(self, env, record, k, rng):
        fn = self._lookup(env, "make_views")
        if fn is None:
            return None
        return fn(record, k, rng)


def load_env_module(path):
    if not path:
        return EnvRegistry(None)
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"ERROR: --env-module not found: {p}")
    spec = importlib.util.spec_from_file_location(f"tracealloc_env_{p.stem}", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return EnvRegistry(mod)


# --------------------------------------------------------------------------
# bank loading (supports NEW contract and OLD cf_dev-style banks)
# --------------------------------------------------------------------------
def _row_key(rec):
    for k in ("instance_id", "record_id", "row_key", "id"):
        if rec.get(k) is not None:
            return rec[k]
    return None


def _load_labels(path):
    labels = {}
    if not Path(path).exists():
        return labels
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            payload = {k: v for k, v in r.items()}
            for k in ("instance_id", "record_id", "row_key", "id"):
                if r.get(k) is not None:
                    labels[r[k]] = payload
    return labels


def load_bank(bank_dir, parent_labels=None, limit=0, start=0):
    """Load roots.blind.jsonl and merge gold from roots.labels.jsonl.

    Both `instance_id` and `record_id` are accepted as the row key.  Label
    rows may carry the answer plus gold-trace fields (trace_rows,
    changed_rows, unchanged_rows, solver_calls).  Records keep every contract
    field they provide; missing new-contract fields get None defaults and old
    banks fall back to record_id / parent_record_id.
    """
    bank = Path(bank_dir)
    blind_path = bank / "roots.blind.jsonl"
    if not blind_path.exists():
        raise SystemExit(f"ERROR: bank has no roots.blind.jsonl: {bank}")
    labels = _load_labels(bank / "roots.labels.jsonl")
    parents = _load_labels(bank / "parents.labels.jsonl")
    if parent_labels:
        for k, v in _load_labels(parent_labels).items():
            parents.setdefault(k, v)

    rows = []
    with open(blind_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rk = _row_key(rec)
            if rk is None:
                raise SystemExit(f"ERROR: blind record without instance_id/record_id: {line[:200]}")
            lab = labels.get(rk)
            if lab is None and rec.get("record_id") is not None:
                lab = labels.get(rec["record_id"])
            if lab is None and rec.get("instance_id") is not None:
                lab = labels.get(rec["instance_id"])
            if lab is None:
                raise SystemExit(f"ERROR: no label for row key {rk!r} in {bank / 'roots.labels.jsonl'}")
            merged = dict(rec)
            for k, v in lab.items():
                if k in ("instance_id", "record_id", "row_key", "id"):
                    continue
                merged[k] = v
            pid = merged.get("parent_id", merged.get("parent_record_id"))
            pa = merged.get("parent_answer")
            if pa is None and pid is not None and pid in parents:
                pa = parents[pid].get("answer")
            root_id = merged.get("root_id")
            if root_id is None:
                # old banks: CF rows are "<parent>/cf<j>"; cluster on the parent
                root_id = pid if pid is not None else rk
            out = {
                "row_key": rk,
                "record_id": rk,               # backward-compat alias
                "instance_id": merged.get("instance_id", rk),
                "env": merged.get("env", "default"),
                "family": merged.get("family", "__unknown__"),
                "split": merged.get("split"),
                "root_id": root_id,
                "parent_id": pid,
                "parent_record_id": pid,       # backward-compat alias
                "view_type": merged.get("view_type"),
                "operator": merged.get("operator"),
                "difficulty": merged.get("difficulty"),
                "messages": merged["messages"],
                "gold": merged.get("answer", lab.get("answer")),
                "parent_answer": pa,
                "answer_map": merged.get("answer_map"),
                "trace_rows": merged.get("trace_rows"),
                "changed_rows": merged.get("changed_rows"),
                "unchanged_rows": merged.get("unchanged_rows"),
                "solver_calls": merged.get("solver_calls"),
                "generation_seed": merged.get("generation_seed"),
                "content_hash": merged.get("content_hash"),
                "n": merged.get("n"),
            }
            rows.append(out)
    rows = rows[start:]
    if limit:
        rows = rows[:limit]
    return rows


# --------------------------------------------------------------------------
# model I/O (lazy heavy imports)
# --------------------------------------------------------------------------
def load_model(base, adapter, device="cuda:0", dtype="bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    tok.padding_side = "left"
    torch_dtype = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch_dtype, device_map=device,
        attn_implementation="sdpa", trust_remote_code=True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


def generate_batch(tok, model, prompts, max_new):
    """Bit-compatible with cf_eval.py: left padding, greedy, eos pad token.

    Returns list of (text, gen_tokens, truncated).
    """
    import torch
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=False).to(model.device)
    in_len = enc["input_ids"].shape[1]
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    eos_id = tok.eos_token_id
    res = []
    for j in range(out.shape[0]):
        gen = out[j][in_len:]
        text = tok.decode(gen, skip_special_tokens=True)
        eos_pos = [i for i, t in enumerate(gen.tolist()) if t == eos_id]
        if eos_pos:
            res.append((text, int(eos_pos[0]) + 1, 0))
        else:
            res.append((text, int(gen.shape[0]), 1))
    return res


# --------------------------------------------------------------------------
# per-row scoring helpers (pure, CPU-testable)
# --------------------------------------------------------------------------
def score_state(env_reg, env, text, trace_rows, changed_rows, unchanged_rows):
    """Compare predicted work rows against solver rows.

    Returns (changed_state_ok, unchanged_state_ok, invalid_trace); the first
    two are None when the record carries no gold trace.  Row-level exact
    match after JSON parsing; unparsable work or row-count mismatch gives
    (0, 0, 1).
    """
    if trace_rows is None:
        return None, None, 0
    work = env_reg.parse_work(env, text)
    if work is None or len(work) != len(trace_rows):
        return 0, 0, 1
    ch = unchanged = None
    if changed_rows is not None:
        ch = int(all(_norm(work[i]) == _norm(trace_rows[i]) for i in changed_rows
                     if 0 <= i < len(trace_rows)))
    if unchanged_rows is not None:
        unchanged = int(all(_norm(work[i]) == _norm(trace_rows[i]) for i in unchanged_rows
                            if 0 <= i < len(trace_rows)))
    return ch, unchanged, 0


def score_row(env_reg, rec, text, gen_tokens, truncated, parent_ok_map=None):
    """Score one decoded row.  Pure function of the record + generated text."""
    env = rec["env"]
    family = rec["family"]
    gold = rec["gold"]
    pred = env_reg.parse_answer(env, text)
    ok = int(env_reg.equals(env, family, pred, gold))
    parse_ok = int(pred is not None)
    pa = rec.get("parent_answer")
    if pa is not None:
        changed = int(not env_reg.equals(env, family, pred, pa))
        correct_change = int(ok == 1 and changed == 1)
    else:
        changed, correct_change = None, None
    pid = rec.get("parent_id")
    parent_ok = parent_ok_map.get(pid) if (pid is not None and parent_ok_map) else None
    ch_ok, un_ok, invalid_trace = score_state(
        env_reg, env, text, rec.get("trace_rows"), rec.get("changed_rows"),
        rec.get("unchanged_rows"))
    return {
        "row_key": rec["row_key"],
        "record_id": rec["record_id"],
        "instance_id": rec.get("instance_id"),
        "env": env,
        "family": family,
        "split": rec.get("split"),
        "root_id": rec["root_id"],
        "parent_id": pid,
        "parent_record_id": pid,
        "view_type": rec.get("view_type"),
        "operator": rec.get("operator"),
        "difficulty": rec.get("difficulty"),
        "gold": gold,
        "parent_answer": pa,
        "pred": pred,
        "ok": ok,
        "parse_ok": parse_ok,
        "truncated": truncated,
        "gen_tokens": gen_tokens,
        "changed": changed,
        "correct_change": correct_change,
        "parent_ok": parent_ok,
        "changed_state_ok": ch_ok,
        "unchanged_state_ok": un_ok,
        "invalid_trace": invalid_trace,
        "text": text[:TEXT_CHARS],
    }


# --------------------------------------------------------------------------
# summarisation (pure, CPU-testable; every metric name the paper may cite)
# --------------------------------------------------------------------------
def _rate(rows, field, denom_rows=None):
    d = denom_rows if denom_rows is not None else rows
    vals = [r[field] for r in d if r.get(field) is not None]
    if not vals:
        return None
    return sum(float(v) for v in vals) / len(vals)


def summarize_group(rows):
    """Metrics for one group of result rows (overall or one family)."""
    n = len(rows)
    out = {"n": n}
    if n == 0:
        return out
    out["accuracy"] = sum(r["ok"] for r in rows) / n
    out["cf_acc"] = out["accuracy"]              # old-compat alias
    out["parse_failure_rate"] = sum(1 - r["parse_ok"] for r in rows) / n
    out["truncation_rate"] = sum(r["truncated"] for r in rows) / n
    out["mean_gen_tokens"] = sum(r["gen_tokens"] for r in rows) / n
    state_rows = [r for r in rows if r.get("changed_state_ok") is not None]
    if state_rows:
        out["state_n"] = len(state_rows)
        out["changed_state_accuracy"] = sum(r["changed_state_ok"] for r in state_rows) / len(state_rows)
        out["unchanged_state_accuracy"] = sum(
            r["unchanged_state_ok"] for r in state_rows
            if r.get("unchanged_state_ok") is not None) / max(
            1, sum(1 for r in state_rows if r.get("unchanged_state_ok") is not None))
        out["invalid_trace_rate"] = sum(r["invalid_trace"] for r in state_rows) / len(state_rows)
    else:
        out["state_n"] = 0
        out["changed_state_accuracy"] = None
        out["unchanged_state_accuracy"] = None
        out["invalid_trace_rate"] = None
    ch_rows = [r for r in rows if r.get("changed") is not None]
    if ch_rows:
        m = len(ch_rows)
        out["responsiveness"] = sum(r["changed"] for r in ch_rows) / m
        out["correct_change_rate"] = sum(r["correct_change"] for r in ch_rows) / m
        out["stale_rate"] = sum(1 for r in ch_rows if r["ok"] == 0 and r["changed"] == 0) / m
    else:
        out["responsiveness"] = None
        out["correct_change_rate"] = None
        out["stale_rate"] = None
    par = [r for r in rows if r.get("parent_ok") is not None]
    if par:
        pc = [r for r in par if r["parent_ok"] == 1]
        pw = [r for r in par if r["parent_ok"] == 0]
        out["parent_n"] = len(par)
        out["p_edited_wrong_given_parent_correct"] = (
            sum(1 for r in pc if r["ok"] == 0 and r.get("changed") == 1) / len(pc)) if pc else None
        out["p_edited_wrong_given_parent_wrong"] = (
            sum(1 for r in pw if r["ok"] == 0 and r.get("changed") == 1) / len(pw)) if pw else None
        out["joint_failure_rate"] = sum(1 for r in pw if r["ok"] == 0) / len(par)
        out["recovered_rate"] = sum(1 for r in pw if r["ok"] == 1) / len(par)
    else:
        out["parent_n"] = 0
        out["p_edited_wrong_given_parent_correct"] = None
        out["p_edited_wrong_given_parent_wrong"] = None
        out["joint_failure_rate"] = None
        out["recovered_rate"] = None
    return out


def summarize(results, consensus=None):
    """Full summary block: overall + per-family + macro + worst family."""
    fams = sorted({r["family"] for r in results})
    per_family = {f: summarize_group([r for r in results if r["family"] == f]) for f in fams}
    overall = summarize_group(results)
    accs = [per_family[f]["accuracy"] for f in fams if per_family[f]["n"] > 0]
    overall["macro"] = (sum(accs) / len(accs)) if accs else None
    overall["worst_family"] = min(accs) if accs else None
    overall["worst_family_name"] = (
        min((f for f in fams if per_family[f]["n"] > 0), key=lambda f: per_family[f]["accuracy"])
        if accs else None)
    if consensus:
        c_n = len(consensus)
        overall["consensus_n"] = c_n
        overall["identity_accuracy"] = sum(c["identity_ok"] for c in consensus) / c_n
        overall["majority_accuracy"] = sum(c["majority_ok"] for c in consensus) / c_n
        overall["oracle_accuracy"] = sum(c["oracle_ok"] for c in consensus) / c_n
        overall["rescue"] = sum(c["rescue"] for c in consensus)
        overall["harm"] = sum(c["harm"] for c in consensus)
        overall["rescue_rate"] = overall["rescue"] / c_n
        overall["harm_rate"] = overall["harm"] / c_n
        tot_views = sum(c["n_views"] for c in consensus)
        overall["view_accuracy"] = (
            sum(sum(c["view_ok"]) for c in consensus) / tot_views) if tot_views else None
        for f in fams:
            sub = [c for c in consensus if c["family"] == f]
            if sub:
                pf = per_family[f]
                pf["identity_accuracy"] = sum(c["identity_ok"] for c in sub) / len(sub)
                pf["majority_accuracy"] = sum(c["majority_ok"] for c in sub) / len(sub)
                pf["oracle_accuracy"] = sum(c["oracle_ok"] for c in sub) / len(sub)
                pf["rescue"] = sum(c["rescue"] for c in sub)
                pf["harm"] = sum(c["harm"] for c in sub)
    return {"overall": overall, "per_family": per_family,
            # old-compat aliases (analyze_vista / make_error_table read these)
            "summary": {f: {"n": per_family[f]["n"],
                            "cf_acc": per_family[f]["accuracy"],
                            "responsiveness": per_family[f]["responsiveness"],
                            "correct_change": per_family[f]["correct_change_rate"]}
                        for f in fams}}


# --------------------------------------------------------------------------
# consensus view assembly
# --------------------------------------------------------------------------
def build_view_groups(rows, env_reg, k, gen_seed):
    """Group rows by root_id.  Each group: list of view dicts
    {view, row (or None for synthesised), messages, answer_map, rec_index}.

    New-contract banks carry one record per view (view_type + answer_map).
    Old banks carry a single record per root; when the env registry provides
    make_views() the K transformed views are synthesised on the fly exactly
    like orbit_eval_v2 (seeded per root index for reproducibility).
    """
    groups = {}
    order = []
    for i, r in enumerate(rows):
        g = r["root_id"]
        if g not in groups:
            groups[g] = []
            order.append(g)
        groups[g].append(i)
    out = []
    for gi, g in enumerate(order):
        idxs = groups[g]
        recs = [rows[i] for i in idxs]
        views = []
        has_view_types = any(r.get("view_type") for r in recs)
        if has_view_types:
            for r, i in zip(recs, idxs):
                views.append({"view": r.get("view_type") or "identity",
                              "row_index": i, "row_key": r["row_key"],
                              "messages": r["messages"],
                              "answer_map": r.get("answer_map"),
                              "gold_view": r["gold"], "synthesised": False})
        else:
            base = recs[0]
            views.append({"view": "identity", "row_index": idxs[0],
                          "row_key": base["row_key"], "messages": base["messages"],
                          "answer_map": None, "gold_view": base["gold"],
                          "synthesised": False})
            rng = random.Random(gen_seed + gi)
            made = env_reg.make_views(base["env"], base, k, rng)
            if made is None:
                if len(recs) == 1:
                    raise SystemExit(
                        "ERROR: --decode consensus needs either view records in the bank "
                        "(view_type/answer_map fields) or a make_views(record, k, rng) hook "
                        f"in --env-module; root {g!r} has neither")
                made = []
            for j, mv in enumerate(made):
                name, messages, amap = mv
                views.append({"view": name or f"g{j}", "row_index": idxs[0],
                              "row_key": f"{base['row_key']}#view{j}",
                              "messages": messages, "answer_map": amap,
                              "gold_view": None, "synthesised": True})
        ident = next((v for v in views if v["view"] in ("identity", "canonical")), views[0])
        out.append({"root_id": g, "family": recs[0]["family"], "env": recs[0]["env"],
                    "identity_view": ident, "views": views,
                    "gold": ident["gold_view"]})
    return out


# --------------------------------------------------------------------------
# parent-prediction join (for conditional metrics)
# --------------------------------------------------------------------------
def load_parent_ok(path):
    """Map row_key -> model ok on the parent (natural) bank, from an
    eval_unified JSON, an old orbit_eval JSON (identity_ok), or a
    predictions.jsonl."""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"ERROR: --parent-eval not found: {p}")
    out = {}
    if p.suffix == ".jsonl":
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                k = r.get("row_key", r.get("record_id", r.get("instance_id")))
                if k is not None and r.get("ok") is not None:
                    out[k] = int(r["ok"])
        return out
    doc = json.loads(p.read_text(encoding="utf-8"))
    for r in doc.get("results", []):
        k = r.get("row_key", r.get("record_id", r.get("instance_id")))
        if k is None:
            continue
        if "ok" in r:
            out[k] = int(r["ok"])
        elif "identity_ok" in r:      # old orbit_eval natural JSON
            out[k] = int(r["identity_ok"])
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def run_decode(args, env_reg):
    rows = load_bank(args.bank, parent_labels=args.parent_labels,
                     limit=args.limit, start=args.start)
    if not rows:
        raise SystemExit("ERROR: bank is empty")
    print(f"rows={len(rows)} bank={args.bank} type={args.bank_type} "
          f"decode={args.decode} k={args.k} adapter={args.adapter}", flush=True)

    parent_ok_map = load_parent_ok(args.parent_eval) if args.parent_eval else None

    tok, model = load_model(args.base, args.adapter, device=args.device, dtype=args.dtype)
    prompts_of = lambda recs: [
        tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
        for r in recs]

    t0 = time.time()
    results = []
    consensus = []

    def decode_prompts(prompts):
        gens = []
        for s in range(0, len(prompts), args.batch):
            gens.extend(generate_batch(tok, model, prompts[s:s + args.batch], args.max_new))
            print(f"  decoded {min(s + args.batch, len(prompts))}/{len(prompts)} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)
        return gens

    if args.decode == "greedy":
        prompts = prompts_of(rows)
        prompt_hashes = [hashlib.sha256(p.encode("utf-8")).hexdigest()[:16] for p in prompts]
        gens = decode_prompts(prompts)
        n_decodes = len(prompts)
        for rec, (text, gt, tr), ph in zip(rows, gens, prompt_hashes):
            r = score_row(env_reg, rec, text, gt, tr, parent_ok_map)
            r["prompt_hash"] = ph
            results.append(r)
    else:
        groups = build_view_groups(rows, env_reg, args.k, args.gen_seed)
        all_prompts, spans = [], []
        for g in groups:
            start = len(all_prompts)
            for v in g["views"]:
                all_prompts.append(tok.apply_chat_template(
                    v["messages"], tokenize=False, add_generation_prompt=True))
            spans.append((start, len(all_prompts)))
        n_decodes = len(all_prompts)
        gens = decode_prompts(all_prompts)
        # per-record rows (each real bank record also gets its own result row)
        rec_rows = {}
        for g, (s0, s1) in zip(groups, spans):
            view_values, view_details = [], []
            identity_idx = None
            for vi, (v, (text, gt, tr)) in enumerate(zip(g["views"], gens[s0:s1])):
                raw = env_reg.parse_answer(g["env"], text)
                if v["view"] in ("identity", "canonical"):
                    decoded = raw
                    if identity_idx is None:
                        identity_idx = vi
                else:
                    decoded = env_reg.inverse_answer_map(
                        g["env"], g["family"], v["view"], v["answer_map"], raw)
                view_values.append(decoded)
                v_ok = int(env_reg.equals(g["env"], g["family"], decoded, g["gold"])) \
                    if decoded is not None else None
                view_details.append({"view": v["view"], "row_key": v["row_key"],
                                     "raw": raw, "decoded": decoded,
                                     "gen_tokens": gt, "truncated": tr,
                                     "canonical_ok": v_ok,
                                     "text": text[:TEXT_CHARS]})
                if not v["synthesised"]:
                    rec = rows[v["row_index"]]
                    r = score_row(env_reg, rec, text, gt, tr, parent_ok_map)
                    r["prompt_hash"] = hashlib.sha256(
                        tok.apply_chat_template(rec["messages"], tokenize=False,
                                                add_generation_prompt=True).encode("utf-8")).hexdigest()[:16]
                    rec_rows[r["row_key"]] = r
            identity = view_values[identity_idx] if identity_idx is not None else None
            majority, count, valid = env_reg.vote(g["env"], g["family"], view_values, identity)
            id_ok = int(env_reg.equals(g["env"], g["family"], identity, g["gold"]))
            maj_ok = int(env_reg.equals(g["env"], g["family"], majority, g["gold"]))
            view_ok = [d["canonical_ok"] for d in view_details if d["canonical_ok"] is not None]
            consensus.append({
                "root_id": g["root_id"], "family": g["family"],
                "identity_key": g["identity_view"]["row_key"],
                "gold": g["gold"], "identity": identity, "majority": majority,
                "majority_count": count, "valid_views": valid,
                "identity_ok": id_ok, "majority_ok": maj_ok,
                "oracle_ok": int(any(view_ok)) if view_ok else 0,
                "rescue": int(id_ok == 0 and maj_ok == 1),
                "harm": int(id_ok == 1 and maj_ok == 0),
                "view_ok": view_ok, "n_views": len(view_ok),
                "view_values": view_values,
                "views": view_details,
            })
        results = [rec_rows[r["row_key"]] for r in rows if r["row_key"] in rec_rows]

    summ = summarize(results, consensus if args.decode == "consensus" else None)
    meta = {
        "harness": "eval_unified.py",
        "adapter": args.adapter,
        "base": args.base,
        "bank": str(Path(args.bank).resolve()),
        "bank_name": Path(args.bank).name,
        "bank_type": args.bank_type,
        "decode": args.decode,
        "k": args.k if args.decode == "consensus" else 1,
        "batch": args.batch,
        "max_new": args.max_new,
        "limit": args.limit,
        "start": args.start,
        "tag": args.tag,
        "seed": args.seed,
        "gen_seed": args.gen_seed,
        "env_module": args.env_module,
        "parent_eval": args.parent_eval,
        "device": args.device,
        "n_rows": len(results),
        "wall_seconds": round(time.time() - t0, 1),
        "eval_decodes": n_decodes,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    doc = {"meta": meta, "overall": summ["overall"], "summary": summ["summary"],
           "per_family": summ["per_family"], "results": results}
    if consensus:
        doc["consensus"] = consensus
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adapter", default=None,
                    help="PEFT adapter dir; omit to evaluate the unadapted base model")
    ap.add_argument("--base", default=DEFAULT_BASE, help="base model path")
    ap.add_argument("--bank", required=True, help="bank directory")
    ap.add_argument("--bank-type", default="cf", choices=BANK_TYPES)
    ap.add_argument("--decode", default="greedy", choices=("greedy", "consensus"))
    ap.add_argument("--k", type=int, default=5, help="views for consensus decode")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=None, help="training seed (metadata only)")
    ap.add_argument("--gen-seed", type=int, default=2026120300,
                    help="seed base for synthesised consensus views")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--env-module", default=None,
                    help="python path to the env registry (equality / answer maps)")
    ap.add_argument("--parent-labels", default=None,
                    help="extra parents.labels.jsonl (outside the bank dir)")
    ap.add_argument("--parent-eval", default=None,
                    help="eval JSON / predictions.jsonl on the PARENT bank giving the "
                         "model's parent_ok, for the conditional error metrics")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args(argv)

    env_reg = load_env_module(args.env_module)
    doc = run_decode(args, env_reg)

    adapter_name = Path(args.adapter).parent.name if args.adapter else "base"
    bank_name = Path(args.bank).name
    tag = args.tag or f"{adapter_name}__{bank_name}_{args.decode}"
    doc["meta"]["tag"] = tag
    out_dir = Path(args.out_dir) if args.out_dir else Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"evalunified_{tag}.json"
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # sidecar predictions.jsonl so every table can be regenerated from
    # predictions alone (no hand-edited numbers anywhere)
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from predictions_dump import write_predictions
        write_predictions(doc["results"], out_dir / f"predictions_{tag}.jsonl", tag=tag)
    except Exception as e:  # never fail the eval because of the sidecar
        print(f"WARN: predictions sidecar failed: {e}", flush=True)

    print(json.dumps({"overall": doc["overall"],
                      "summary": doc["summary"]}, indent=2), flush=True)
    print(f"wrote {out_path}", flush=True)
    return doc


if __name__ == "__main__":
    main()
