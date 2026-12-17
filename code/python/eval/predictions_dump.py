"""Write predictions.jsonl so every table/figure can be regenerated from
predictions alone (the reviewer demanded no hand-edited LaTeX numbers).

One JSON line per instance:
  tag, row_key, family, env, split, root_id, parent_id, view_type, difficulty,
  prompt_hash, gold, pred, ok, parse_ok, truncated, changed, gen_tokens

prompt_hash is the sha256 (first 16 hex chars) of the exact rendered prompt
string that was fed to the chat template; eval_unified.py records it per row.

Usage:
  python predictions_dump.py --eval-json out/evalunified_TAG.json [--eval-json ...] \
      --out predictions.jsonl

eval_unified.py also calls write_predictions() directly to drop a sidecar
predictions_<tag>.jsonl next to every eval JSON.
"""
import argparse
import json
from pathlib import Path

FIELDS = ("tag", "row_key", "family", "env", "split", "root_id", "parent_id",
          "view_type", "difficulty", "prompt_hash", "gold", "pred", "ok",
          "parse_ok", "truncated", "changed", "gen_tokens")

# backward-compat: old cf_eval / orbit_eval JSONs key rows by record_id
KEYS = ("row_key", "record_id", "instance_id", "id")


def row_key_of(r):
    for k in KEYS:
        if r.get(k) is not None:
            return r[k]
    return None


def to_prediction(row, tag=None):
    p = {
        "tag": tag or row.get("tag"),
        "row_key": row_key_of(row),
        "family": row.get("family"),
        "env": row.get("env"),
        "split": row.get("split"),
        "root_id": row.get("root_id", row.get("parent_record_id")),
        "parent_id": row.get("parent_id", row.get("parent_record_id")),
        "view_type": row.get("view_type"),
        "difficulty": row.get("difficulty"),
        "prompt_hash": row.get("prompt_hash"),
        "gold": row.get("gold"),
        "pred": row.get("pred"),
        "ok": row.get("ok", row.get("identity_ok")),
        "parse_ok": row.get("parse_ok"),
        "truncated": row.get("truncated"),
        "changed": row.get("changed"),
        "gen_tokens": row.get("gen_tokens"),
    }
    return p


def write_predictions(results, path, tag=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(to_prediction(r, tag), ensure_ascii=False) + "\n")
    return len(results)


def load_eval_results(path):
    """Accept eval_unified JSONs, old cf_eval JSONs (results[].ok) and old
    orbit_eval JSONs (results[].identity_ok)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    tag = None
    if isinstance(doc, dict):
        tag = (doc.get("meta") or {}).get("tag")
        rows = doc.get("results", [])
    elif isinstance(doc, list):
        rows = doc
    else:
        raise SystemExit(f"ERROR: unsupported eval file {path}")
    return rows, tag


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-json", action="append", required=True,
                    help="eval JSON (repeatable); rows are concatenated")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    n = 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for p in args.eval_json:
            rows, tag = load_eval_results(p)
            if tag is None:
                tag = Path(p).stem
            for r in rows:
                f.write(json.dumps(to_prediction(r, tag), ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} predictions -> {out}")


if __name__ == "__main__":
    main()
