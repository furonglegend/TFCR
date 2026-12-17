# -*- coding: utf-8 -*-
"""Route the table generators into main.tex markers instead of tables/*.tex."""
import io

AR = r"E:\pyproject\rldata\tracealloc\python\report\analyze_results.py"
MTS = r"E:\pyproject\rldata\tracealloc\python\report\make_tab_scale.py"
MSS = r"E:\pyproject\rldata\tracealloc\python\report\make_scale_section.py"

# 1. analyze_results: tex() splices, and the status line names main.tex
s = io.open(AR, encoding="utf-8").read()
old = ('def tex(path, lines):\n'
       '    os.makedirs(LATEX, exist_ok=True)\n'
       '    open(path, "w", encoding="utf-8", newline="\\n").write("\\n".join(lines) + "\\n")\n')
new = ('def tex(path, lines):\n'
       '    name = os.path.basename(path)[4:-4]\n'
       '    inline_tables.write_table(name, "\\n".join(lines) + "\\n")\n')
assert old in s, "tex helper"
s = s.replace(old, new, 1)
assert "import inline_tables" not in s
s = s.replace("import json\nimport os\n", "import json\nimport os\n\nimport inline_tables\n", 1)
s = s.replace('    make = os.path.join(LATEX, "tab_main.tex")\n',
              '    make = "the table markers of main.tex"\n', 1)
io.open(AR, "w", encoding="utf-8", newline="\n").write(s)

# 2. make_tab_scale: build_text returns the table, nothing is written
s = io.open(MTS, encoding="utf-8").read()
s = s.replace("def main():\n    docs = load()", "def build_text(docs=None):\n    docs = load() if docs is None else docs", 1)
s = s.replace('    if not any(r[3] is not None for r in rows if r[0] != 1.2):\n        print("scaling rows not ready")\n        return\n',
              '    if not any(r[3] is not None for r in rows if r[0] != 1.2):\n        print("scaling rows not ready")\n        return None\n', 1)
s = s.replace('    if any(v is None for _, _, vals, _ in rows for v in vals):\n        print("scaling rows incomplete, table not written")\n        return\n',
              '    if any(v is None for _, _, vals, _ in rows for v in vals):\n        print("scaling rows incomplete, table not written")\n        return None\n', 1)
old_tail = ('    lines += [B + "bottomrule", B + "end{tabular}}", B + "end{table}"]\n'
            '    os.makedirs(LATEX, exist_ok=True)\n'
            '    open(os.path.join(LATEX, "tab_scale.tex"), "w", encoding="utf-8", newline=chr(10)).write(\n'
            '        chr(10).join(lines) + chr(10))\n'
            '    print("wrote tab_scale.tex")\n')
new_tail = ('    lines += [B + "bottomrule", B + "end{tabular}}", B + "end{table}"]\n'
            '    return chr(10).join(lines) + chr(10)\n')
assert old_tail in s, "tab_scale tail"
s = s.replace(old_tail, new_tail, 1)
assert 'if __name__ == "__main__":\n    main()\n' in s
s = s.replace('if __name__ == "__main__":\n    main()\n',
              'def main():\n    text = build_text()\n    print("tab_scale ready" if text else "tab_scale not ready")\n\n\n'
              'if __name__ == "__main__":\n    main()\n', 1)
io.open(MTS, "w", encoding="utf-8", newline="\n").write(s)

# 3. the scaling section carries the table inline
s = io.open(MSS, encoding="utf-8").read()
assert "input{tables/tab_scale}" in s
s = s.replace('    text.append(BS + "input{tables/tab_scale}")\n',
              '    text.append(tab_text.rstrip(chr(10)))\n', 1)
s = s.replace("import analyze_results as ar  # noqa: E402",
              "import analyze_results as ar  # noqa: E402\nimport make_tab_scale as mts  # noqa: E402", 1)
anchor = '    BS = chr(92)\n    text = []'
assert anchor in s
s = s.replace(anchor,
              '    tab_text = mts.build_text(docs)\n'
              '    if tab_text is None:\n'
              '        print("scale table not ready, section not written")\n'
              '        return 4\n\n' + anchor, 1)
io.open(MSS, "w", encoding="utf-8", newline="\n").write(s)
print("generators routed to one tex")
