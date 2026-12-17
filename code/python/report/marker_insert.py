# -*- coding: utf-8 -*-
"""Inline the existing tables/*.tex into main.tex once, with markers."""
import io
import os

TA = r"E:\pyproject\rldata\tracealloc"
MAIN = os.path.join(TA, "latex", "main.tex")
TAB = os.path.join(TA, "latex", "tables")
NAMES = ["data", "main", "state", "ablate", "stats", "apples"]

s = io.open(MAIN, encoding="utf-8").read()
for name in NAMES:
    src = os.path.join(TAB, "tab_%s.tex" % name)
    body = io.open(src, encoding="utf-8").read().rstrip("\n")
    old = "\\input{tables/tab_%s}" % name
    begin = "%% TAB-%s-BEGIN" % name.upper()
    end = "%% TAB-%s-END" % name.upper()
    assert old in s, old
    s = s.replace(old, begin + "\n" + body + "\n" + end, 1)
io.open(MAIN, "w", encoding="utf-8", newline="\n").write(s)
left = [l for l in s.splitlines() if l.strip().startswith("\\input{tables/")]
print("inlined", len(NAMES), "tables; remaining table inputs:", left)
