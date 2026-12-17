# -*- coding: utf-8 -*-
"""Build the repetition control pool: the 204 canonical views repeated to 1088 rows."""
import io
import json
import random

SRC = r"E:\pyproject\rldata\tracealloc\data\pools\canonical.jsonl"
OUT = r"E:\pyproject\rldata\tracealloc\data\pools\canrep.jsonl"

rows = [json.loads(l) for l in io.open(SRC, encoding="utf-8") if l.strip()]
assert len(rows) == 204, len(rows)

target = 1088
copies = target // len(rows)
extra = target - copies * len(rows)

pool = []
for c in range(copies):
    pool.extend(rows)
pool.extend(rows[:extra])

rng = random.Random(2026)
rng.shuffle(pool)

with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
    for r in pool:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

roots = {r["root_id"] for r in pool}
hashes = {r["content_hash"] for r in pool}
print("rows", len(pool), "distinct roots", len(roots), "distinct prompts", len(hashes))
