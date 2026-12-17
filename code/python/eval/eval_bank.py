"""Evaluate one adapter on one bank with a single greedy decode.

The reply must be one JSON object; the answer field is compared with the
solver's gold answer through a normalizer that treats ints, lists and
strings structurally.  Every failure mode is counted: a parse failure is a
wrong answer, not a skipped row, and truncation is reported separately.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "/home/fr/scaler-aij/research_next_20261201_staging/models/Qwen2.5-7B-Instruct"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "envs"))
try:
    import registry as reg
except Exception:
    reg = None


def norm(v):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, list):
        return tuple(norm(x) for x in v)
    if isinstance(v, str):
        return v.strip()
    return v


def same(a, b):
    return norm(a) == norm(b)


def parse_obj(text):
    i = text.find("{")
    while i >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[i:])
        except Exception:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and "answer" in obj:
            return obj, True
        i = text.find("{", i + 1)
    return None, False


def instance_of(row):
    for m in row.get("messages") or []:
        c = m.get("content") or ""
        k = c.rfind("INSTANCE: ")
        if k >= 0:
            try:
                return json.loads(c[k + len("INSTANCE: "):])
            except Exception:
                return None
    return None


def state_score(row, obj):
    if reg is None or obj is None:
        return None
    x = instance_of(row)
    if x is None:
        return None
    try:
        gold = reg.solve(row["family"], x)["work"]
    except Exception:
        return None
    pred = obj.get("work")
    if not isinstance(pred, list):
        return {"rows": len(gold), "correct": 0, "trace": 0}
    n = max(len(gold), len(pred))
    c = 0
    for a, b in zip(gold, pred):
        if json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True):
            c += 1
    return {"rows": n, "correct": c, "trace": int(pred == gold)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--family", default="", help="restrict to one family name")
    ap.add_argument("--text-chars", type=int, default=400, help="characters of the raw output to store")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.bank, encoding="utf-8") if l.strip()]
    if args.family:
        rows = [r for r in rows if r.get("family") == args.family]
    if args.limit:
        rows = rows[:args.limit]
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        BASE, torch_dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", trust_remote_code=True)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
               for r in rows]
    results = []
    t0 = time.time()
    for s in range(0, len(prompts), args.batch):
        chunk = prompts[s:s + args.batch]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=False).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        for j in range(out.shape[0]):
            r = rows[s + j]
            gen = out[j][enc["input_ids"].shape[1]:]
            text = tok.decode(gen, skip_special_tokens=True)
            obj, ok = parse_obj(text)
            pred = obj['answer'] if ok else None
            st = state_score(r, obj) if ok else None
            rec = {"record_id": r.get("record_id"), "family": r.get("family"),
                   "view_type": r.get("view_type"), "edit_type": r.get("edit_type"),
                   "root_id": r.get("root_id"),
                   "gold": r.get("gold"), "parent_answer": r.get("parent_answer"),
                   "pred": pred if isinstance(pred, (int, float, str, list)) else str(pred),
                   "parsed": ok, "ok": int(ok and same(pred, r.get("gold"))),
                   "responsive": (None if r.get("parent_answer") is None
                                  else int(ok and not same(pred, r.get("parent_answer")))),
                   "correct_change": (None if r.get("parent_answer") is None
                                      else int(ok and same(pred, r.get("gold"))
                                               and not same(pred, r.get("parent_answer")))),
                   "truncated": int(len(gen) >= args.max_new),
                   "row_correct": (st["correct"] if st else None),
                   "row_total": (st["rows"] if st else None),
                   "trace_ok": (st["trace"] if st else None),
                   "text": text[:args.text_chars]}
            results.append(rec)

    def rate(rs, k):
        vals = [r[k] for r in rs if r[k] is not None]
        return (round(100.0 * sum(vals) / max(1, len(vals)), 2), len(vals))

    by_fam = defaultdict(list)
    for r in results:
        by_fam[r["family"]].append(r)
    summary = {"n": len(results), "tag": args.tag, "bank": args.bank,
               "accuracy": rate(results, "ok")[0],
               "parse_rate": rate(results, "parsed")[0],
               "responsive": rate(results, "responsive"),
               "correct_change": rate(results, "correct_change"),
               "truncated": rate(results, "truncated")[0],
               "row_acc": round(100.0 * sum(r["row_correct"] for r in results if r["row_correct"] is not None)
                                / max(1, sum(r["row_total"] for r in results if r["row_total"] is not None)), 2),
               "trace_acc": round(100.0 * sum(r["trace_ok"] for r in results if r["trace_ok"] is not None)
                                  / max(1, len([r for r in results if r["trace_ok"] is not None])), 2),
               "by_family": {f: {"n": len(rs), "acc": rate(rs, "ok")[0],
                                  "responsive": rate(rs, "responsive"),
                                  "correct_change": rate(rs, "correct_change"),
                                  "parse": rate(rs, "parsed")[0]}
                             for f, rs in by_fam.items()},
               "by_edit_type": {t: {"n": len(rs), "acc": rate(rs, "ok")[0]}
                                for t, rs in ((t, [r for r in results if r["edit_type"] == t])
                                              for t in sorted({r["edit_type"] for r in results}))},
               "seconds": round(time.time() - t0, 1)}
    json.dump({"summary": summary, "results": results},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
