# -*- coding: utf-8 -*-
"""Move the declarations between the appendix and the references, as AIJ prints them."""
import io

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
s = io.open(P, encoding="utf-8").read()

start = s.find(r"\section*{CRediT authorship contribution statement}")
end = s.find(r"\end{document}")
assert start > 0 and end > start
block = s[start:end]
s = s[:start] + s[end:]

anchor = r"\bibliographystyle{elsarticle-num}"
assert anchor in s
s = s.replace(anchor, block + anchor, 1)

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("declarations moved before the bibliography")
