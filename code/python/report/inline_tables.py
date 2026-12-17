# -*- coding: utf-8 -*-
"""Keep the manuscript in one tex file: table bodies live between markers.

Every generator that used to write `latex/tables/tab_<name>.tex` now calls
`write_table`, which replaces the block between `% TAB-<NAME>-BEGIN` and
`% TAB-<NAME>-END` inside `latex/main.tex`.  The manuscript therefore
compiles from `main.tex` alone, with no `\\input` of generated files.
"""
import io
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.dirname(os.path.dirname(HERE))
MAIN = os.path.join(TA, "latex", "main.tex")


def markers(name):
    key = name.upper()
    return "%% TAB-%s-BEGIN" % key, "%% TAB-%s-END" % key


def write_table(name, body):
    begin, end = markers(name)
    s = io.open(MAIN, encoding="utf-8").read()
    i, j = s.find(begin), s.find(end)
    if i < 0 or j < i:
        raise SystemExit("markers for table %s are missing in main.tex" % name)
    s = s[:i] + begin + "\n" + body.rstrip("\n") + "\n" + s[j:]
    io.open(MAIN, "w", encoding="utf-8", newline="\n").write(s)
    print("table %s spliced into main.tex" % name)
    return True
