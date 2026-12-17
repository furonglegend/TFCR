"""Emit tab_state.tex: state level row accuracy and exact trace rate per arm.

Both numbers need only the bank instance and the solver, so they are defined
without a parent trace.  Cells are means over every seed that has a result.
"""
import glob
import json
import os

B = chr(92)
HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(TA, "results")
LATEX = os.path.join(TA, "latex", "tables")
ARMS = ["base", "canonical", "sym", "cf", "cors", "trace"]
BANKS = [("dev", "dev"), ("ho", "held-out"), ("new", "new families")]


def main():
    docs = {}
    for p in sorted(glob.glob(os.path.join(RES, "*.json"))):
        name = os.path.basename(p)[:-5]
        try:
            docs[name] = json.load(open(p, encoding="utf-8"))["summary"]
        except Exception:
            continue
    header = ["Method"] + ["{} row / trace".format(b) for _, b in BANKS]
    lines = [B + "begin{table}[t]", B + "centering",
             B + "caption{State level accuracy: percentage of solver rows reproduced and percentage of traces exactly reproduced, means over seeds.}",
             B + "label{tab:state}", B + "resizebox{" + B + "textwidth}{!}{",
             B + "begin{tabular}{l" + "c" * len(BANKS) + "}", B + "toprule",
             " & ".join(header) + " " + B * 2, B + "midrule"]
    for arm in ARMS:
        cells = []
        for short, _ in BANKS:
            rows = [s for n, s in docs.items()
                    if n.startswith(("tr_{}_".format(arm), "trL_{}_".format(arm), "trW_{}_".format(arm))) and n.endswith("_" + short)]
            ra = [s.get("row_acc") for s in rows if s.get("row_acc") is not None]
            ta = [s.get("trace_acc") for s in rows if s.get("trace_acc") is not None]
            if ra and ta:
                mra = sum(ra) / len(ra)
                mta = sum(ta) / len(ta)
                cells.append("{:.1f} / {:.1f}".format(mra, mta))
            else:
                cells.append("--")
        row = arm + " & " + " & ".join(cells) + " " + B * 2
        lines.append(row)
    lines += [B + "bottomrule", B + "end{tabular}}", B + "end{table}"]
    os.makedirs(LATEX, exist_ok=True)
    open(os.path.join(LATEX, "tab_state.tex"), "w", encoding="utf-8", newline=chr(10)).write(
        chr(10).join(lines) + chr(10))
    print("wrote tab_state with", len(docs), "result files")


if __name__ == "__main__":
    main()
