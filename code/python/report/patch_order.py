# -*- coding: utf-8 -*-
"""Move the extra figures after the proofs and rename the stats table rows."""
import io

TA = r"E:\pyproject\rldata\tracealloc"
BS = chr(92)

# 1. appendix order: proofs first, figures after
p = TA + BS.join(["", "latex", "main.tex"])
s = io.open(p, encoding="utf-8").read()
i = s.find(BS + "section{Additional figures}")
j = s.find(BS + "section{Proofs}")
assert i > 0 and j > i
block = s[i:j]
s = s[:i] + s[j:]
k = s.find(BS + "bibliographystyle{elsarticle-harv}")
assert k > 0
s = s[:k] + block + s[k:]
io.open(p, "w", encoding="utf-8", newline="\n").write(s)
print("appendix figures moved after the proofs")

# 2. stats table rows in paper terms
p = TA + BS.join(["", "python", "report", "analyze_results.py"])
s = io.open(p, encoding="utf-8").read()
old = 'lines.append("%s $-$ %s & %s & %s & %+.1f & [%+.1f, %+.1f] & %.3f & %.3f & %.3f " + chr(92) * 2\n                         % (arm_a, arm_b, bank, key, obs, lo, hi, p, p_low, p_high))'
if old in s:
    s = s.replace(old, old.replace("% (arm_a, arm_b,", "% (arm_label(arm_a), arm_label(arm_b),"), 1)
    io.open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("stats rows renamed")
else:
    print("stats row pattern not found")

# 3. conclusion wording
p = TA + BS.join(["", "latex", "main.tex"])
s = io.open(p, encoding="utf-8").read()
a = "the symmetry pool matches it on the original families and falls back where the dependency is deep"
b = "the symmetry pool comes close on the original families and falls back where the dependency is deep"
if a in s:
    s = s.replace(a, b, 1)
    io.open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("conclusion softened")
else:
    print("conclusion pattern not found")
