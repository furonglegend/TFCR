# -*- coding: utf-8 -*-
"""Repair references damaged by a carriage return and add the two missing ones."""
import io

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
BS = chr(92)
s = io.open(P, encoding="utf-8").read()

# a damaged reference reads: Figure~ <CR> ef{...}, and universal newline
# rendering shows it as a line split after "Figure~"
for kind in ("Figure", "Table", "Section"):
    s = s.replace(kind + "~\nef{", kind + "~" + BS + "ref{")

# add the two references that the earlier attempt missed, built without
# backslash literals in this file
ref_main = "Table~" + BS + "ref{tab:main}"
ref_apples = "Table~" + BS + "ref{tab:apples}"
a1 = ref_main + " reports family macro accuracy on the six banks, Figure~" + BS + "ref{fig:main} shows the same matrix as bars, and Table~" + BS + "ref{tab:state} reports the state metrics, which need only the bank instance and the solver."
b1 = ref_main + " reports family macro accuracy on the six banks, and Table~" + BS + "ref{tab:state} reports the state metrics, which need only the bank instance and the solver."
if a1 in s:
    pass
elif b1 in s:
    s = s.replace(b1, a1, 1)
else:
    print("main results sentence not found")

a2 = ref_apples + " and Figure~" + BS + "ref{fig:apples} report the diagnosis that motivated the preserved rows of the alignment on the recursive family."
b2 = ref_apples + " reports the diagnosis that motivated the preserved rows of the alignment on the recursive family."
if a2 in s:
    pass
elif b2 in s:
    s = s.replace(b2, a2, 1)
else:
    print("apples sentence not found")

io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("repairs done, CR left:", s.count(chr(13)))
