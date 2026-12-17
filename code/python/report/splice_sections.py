# -*- coding: utf-8 -*-
"""Splice the rewritten Section 3 and Section 5 into main.tex, then audit the splice."""
import io
import re
import sys

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
S3 = r"E:\pyproject\rldata\tracealloc\latex\sections\sec3_method.tex"
S5 = r"E:\pyproject\rldata\tracealloc\latex\sections\sec5_experiments.tex"

main = io.open(P, encoding="utf-8").read()
new3 = io.open(S3, encoding="utf-8").read().strip() + "\n\n"
new5 = io.open(S5, encoding="utf-8").read().strip() + "\n\n"

a = main.find(r"\section{Methodology}")
b = main.find(r"\section{Theoretical analysis}")
c = main.find(r"\section{Experiments}")
d = main.find(r"\section{Discussion}")
assert 0 < a < b < c < d, (a, b, c, d)

old3 = main[a:b]
old5 = main[c:d]

audit = []


def tokens(t):
    return {
        "labels": sorted(set(re.findall(r"\\label\{([^}]+)\}", t))),
        "refs": sorted(set(re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", t))),
        "cites": sorted({k.strip() for g in re.findall(r"\\cite[pt]?\{([^}]+)\}", t) for k in g.split(",")}),
        "numbers": sorted(re.findall(r"\d+(?:\.\d+)?", t)),
    }


for name, old, new in (("Section 3", old3, new3), ("Section 5", old5, new5)):
    to, tn = tokens(old), tokens(new)
    for key in ("labels", "refs", "cites"):
        missing = [x for x in to[key] if x not in tn[key]]
        extra = [x for x in tn[key] if x not in to[key]]
        if missing or extra:
            audit.append(f"{name} {key} missing={missing} extra={extra}")
    from collections import Counter
    co, cn = Counter(to["numbers"]), Counter(tn["numbers"])
    lost = sorted((co - cn).items())
    gained = sorted((cn - co).items())
    if lost or gained:
        audit.append(f"{name} numbers lost={lost[:20]} gained={gained[:20]}")

main = main[:a] + new3 + main[b:c] + new5 + main[d:]
io.open(P, "w", encoding="utf-8", newline="\n").write(main)
print("spliced")
for line in audit:
    print("AUDIT:", line)
if not audit:
    print("audit clean: every label, reference, citation and number preserved")
