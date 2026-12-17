# -*- coding: utf-8 -*-
"""Human readable arm names in the main and state tables."""
import io
import re

P = r"E:\pyproject\rldata\tracealloc\python\report\analyze_results.py"
s = io.open(P, encoding="utf-8").read()

MAP = '''
ARMNAME = {"L": "frozen policy", "canonical": "canonical", "symmetry": "symmetry",
           "counterfactual": "counterfactual", "cors": "mixed",
           "alloc-failure": "allocation, mined", "alloc-random": "allocation, uniform",
           "trace-full": "full pool", "mask-same-pool": "masked, mixed pool",
           "update-only": "update weight", "lambda-four": "update weight four",
           "curriculum": "curriculum", "sparse": "three views per root"}


def arm_label(a):
    return ARMNAME.get(a, a)

'''

if "def arm_label" not in s:
    anchor = "def table_main(docs, arms, banks):"
    assert anchor in s
    s = s.replace(anchor, MAP + "\n" + anchor, 1)

s = s.replace('lines.append("%s ($%d$) & " % (arm, len(seeds))',
              'lines.append("%s ($%d$) & " % (arm_label(arm), len(seeds))', 1)
s = s.replace('lines.append(arm + " & " + " & ".join(cells)',
              'lines.append(arm_label(arm) + " & " + " & ".join(cells)', 1)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("arm labels patched", "arm_label(arm)" in s)
