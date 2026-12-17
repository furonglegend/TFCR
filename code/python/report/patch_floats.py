# -*- coding: utf-8 -*-
"""Relax the float placement limits so figures and tables interleave with text."""
import io

P = r"E:\pyproject\rldata\tracealloc\latex\main.tex"
BS = chr(92)
s = io.open(P, encoding="utf-8").read()

if "topfraction" not in s:
    anchor = BS + "usepackage{float}"
    assert anchor in s
    add = (anchor + "\n"
           + BS + "renewcommand{" + BS + "topfraction}{0.9}\n"
           + BS + "renewcommand{" + BS + "bottomfraction}{0.8}\n"
           + BS + "renewcommand{" + BS + "textfraction}{0.07}\n"
           + BS + "renewcommand{" + BS + "floatpagefraction}{0.7}\n"
           + BS + "setcounter{topnumber}{3}\n"
           + BS + "setcounter{bottomnumber}{2}\n"
           + BS + "setcounter{totalnumber}{4}\n")
    s = s.replace(anchor, add, 1)
    io.open(P, "w", encoding="utf-8", newline="\n").write(s)
    print("float parameters set")
else:
    print("already set")
