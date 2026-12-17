# -*- coding: utf-8 -*-
"""Assemble the delivery: one python folder and one latex folder.

The package holds the code tree, the data manifests, every result JSON that
the tables read, the manuscript source and its compiled PDF.  The command
that rebuilds each artifact is written into the top level README so the two
folders can be used on their own.
"""
import os
import shutil

ROOT = r"E:\pyproject\rldata\tracealloc"
OUT = r"E:\pyproject\rldata\deliverables\2026-12-08_tracealloc_v2"

PY_DIRS = ["python/envs", "python/train", "python/eval", "python/run",
          "python/report", "python/tests",
          "data", "analysis", "results", "queue_local"]
LATEX = ["main.tex", "main.pdf", "refs.bib", "elsarticle.cls", "elsarticle-num.bst"]
LATEX_DIRS = ["figures"]


def cp_tree(src, dst):
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", "*.aux", "*.log", "*.out", "*.blg"))


def main():
    py_out = os.path.join(OUT, "python")
    tx_out = os.path.join(OUT, "latex")
    os.makedirs(py_out, exist_ok=True)
    os.makedirs(tx_out, exist_ok=True)

    for rel in PY_DIRS:
        src = os.path.join(ROOT, rel.replace("/", os.sep))
        if not os.path.isdir(src):
            continue
        dst = os.path.join(py_out, os.path.basename(rel)) if rel.startswith("python/") else os.path.join(py_out, rel)
        cp_tree(src, dst)
    shutil.copy2(os.path.join(ROOT, "README.md"), os.path.join(py_out, "README.md"))

    for f in LATEX:
        src = os.path.join(ROOT, "latex", f)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(tx_out, f))
    for d in LATEX_DIRS:
        cp_tree(os.path.join(ROOT, "latex", d), os.path.join(tx_out, d))

    readme = """# Certified counterfactual trace supervision

Two folders.  `python/` holds the environment library, the six families
with exact solvers, the pool builders, the trainer, the evaluator, the
report scripts that emit every table and figure, the test suite and every
result JSON the manuscript reads.  `latex/` holds one `main.tex`, the
the `figures/` as vector PDF and the compiled
`main.pdf`.

## Rebuild the manuscript

    cd latex
    pdflatex main.tex
    bibtex main
    pdflatex main.tex
    pdflatex main.tex

## Rebuild the tables and the figures

    cd python
    python report/analyze_results.py
    python report/make_tab_state.py
    python report/make_tab_scale.py
    python report/diagnose_apples.py
    python report/make_figures_v3.py

Every number in a table comes from a JSON in `results/`, so a rerun of
these scripts refreshes the whole manuscript.

## Train one arm

The trainer continues from a frozen adapter, stops on the supervised token
count and writes the adapter under `--out`.  See `python/README.md` for
the full command list, the scaling commands and the GPU rules.

    export PYTHONPATH=<training deps>:<this folder>/envs
    python3 train/train_alloc.py --pool data/pools/cors.jsonl \\
        --out <adapter dir> --tag trW_cors_s17 --seed 17 \\
        --batch 2 --accum 8 --lr 1e-5 --budget-target-tokens 1200000 \\
        --adapter <frozen adapter L>

## Evaluate one arm on one bank

    python3 eval/eval_bank.py --adapter <adapter dir>/adapter \\
        --bank data/banks/dev_legacy.jsonl --batch 8 \\
        --out results/<tag>_dev.json --tag <tag>_dev

## Gate

    python tests/test_envs.py

The gate checks every solver against a brute force enumeration, every edit
certificate, determinism and the mask integrity of the rendered pools.
"""
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(readme)
    print("packaged into", OUT)


if __name__ == "__main__":
    main()
