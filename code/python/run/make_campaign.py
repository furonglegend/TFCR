"""Generate pool variants and queue job scripts for the campaign phases.

Every job script is self contained: it exports the server environment, runs one
training or one evaluation, and writes its JSON into the shared results
directory.  The script does not start anything itself; iterate.py launches
one script per free GPU from the server side queue.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(TA, "data")
PY = "/97/fr/tracealloc/python"
DEPS = "/home/fr/scaler-aij/research_next_20261201_staging/training_deps"
ADAPTERS = "/98/fr_orbit_x_v2/tracealloc_runs"
V1_ARMS = "/98/fr_orbit_x_v2/arms"
L_INIT = "/raid/fr_codex_scaler_next_20261202/frontier_balance_v1/paired_order_v2/seed17_L/checkpoints/final"

POOLS = {
    "canonical": lambda r: r["view_type"] == "canonical",
    "sym": lambda r: r["view_type"] in ("canonical", "symmetry"),
    "cf": lambda r: r["view_type"] in ("canonical", "counterfactual"),
    "cors": lambda r: r["view_type"] in ("canonical", "symmetry", "counterfactual"),
    "trace": lambda r: True,
}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_pools():
    pool = load_jsonl(os.path.join(DATA, "train", "pool.jsonl"))
    out = os.path.join(DATA, "pools")
    os.makedirs(out, exist_ok=True)
    for name, keep in POOLS.items():
        rs = [r for r in pool if keep(r)]
        dst = os.path.join(out, name + ".jsonl")
        with open(dst, "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(rs), "->", dst)


def sh_head():
    lines = ["#!/bin/bash", "set -e",
             "source /97/fr/tracealloc/queue/head.sh",
             "export PYTHONPATH=%s:%s/envs" % (DEPS, PY),
             "export TOKENIZERS_PARALLELISM=false",
             "export HF_HUB_OFFLINE=1",
             "cd /97/fr/tracealloc"]
    return chr(10).join(lines) + chr(10)


def train_job(name, pool, tag, seed, extra="", budget=1200000):
    return sh_head() + (
        f"python3 {PY}/train/train_alloc.py --pool {pool} --out {ADAPTERS} "
        f"--tag {tag} --seed {seed} --batch 2 --accum 8 --lr 1e-5 "
        f"--adapter {L_INIT} "
        f"--budget-target-tokens {budget} --epochs 3 {extra}\n")


def eval_job(name, adapter, bank, out):
    wait = ""
    if adapter and not adapter.startswith("/98/fr_orbit_x_v2/arms"):
        wait = (f"for i in $(seq 1 240); do [ -d {adapter}/adapter ] && break; sleep 30; done\n")
    ad = f"--adapter {adapter}/adapter " if adapter else ""
    return sh_head() + wait + (
        f"python3 {PY}/eval/eval_bank.py {ad}--bank {bank} --out /97/fr/tracealloc/results/{out} "
        f"--tag {out[:-5]} --batch 8\n")


def write_scripts(jobs, subdir):
    d = os.path.join(TA, "queue_local", subdir)
    os.makedirs(d, exist_ok=True)
    for fn, body in jobs:
        with open(os.path.join(d, fn), "w", encoding="utf-8", newline="\n") as f:
            f.write(body)
    print(len(jobs), "scripts ->", d)


def gate1(seed):
    B = "/97/fr/tracealloc/data/banks"
    jobs = []
    for arm in ("cors", "cfonly"):
        adapter = f"{V1_ARMS}/{arm}_s17"
        jobs.append((f"01_E_g1b_{arm}_dev.sh",
                     eval_job(arm, adapter, f"{B}/dev_legacy.jsonl", f"g1b_{arm}_dev.json")))
    return jobs


def phase3(seeds=(17, 23, 29), arms=("canonical", "cf", "cors", "trace")):
    B = "/97/fr/tracealloc/data/banks"
    P = "/97/fr/tracealloc/data/pools"
    jobs = []
    done = {("cors", 17), ("trace", 17)}
    for seed in seeds:
        for arm in arms:
            if (arm, seed) in done:
                continue
            tag = f"trW_{arm}_s{seed}"
            extra = ""
            if arm == "trace":
                extra = "--lambda-update 0.5 --lambda-preserve 0.3 --curriculum difficulty --curriculum-stages 3"
            jobs.append((f"10_T3_{arm}_s{seed}.sh",
                         train_job(arm, f"{P}/{arm}.jsonl", tag, seed, extra)))
            for bank, bname in [("dev_legacy", "dev"), ("heldout_legacy", "ho"),
                                ("dev_two_legacy", "two"), ("dev_new", "new"),
                                ("nat_legacy", "nat"), ("nat_new", "natnew")]:
                jobs.append((f"20_E3_{arm}_s{seed}_{bname}.sh",
                             eval_job(arm, f"{ADAPTERS}/{tag}", f"{B}/{bank}.jsonl",
                                      f"trW_{arm}_s{seed}_{bname}.json")))
    return jobs


def gate2v(seed=17, budget=350000):
    B = "/97/fr/tracealloc/data/banks"
    P = "/97/fr/tracealloc/data/pools"
    jobs = []
    jobs.append(("05_T_g2c_cors.sh", train_job("cors", f"{P}/cors.jsonl", f"trV_cors_s{seed}", seed, budget=budget)))
    jobs.append(("05_T_g2c_trace.sh", train_job(
        "trace", f"{P}/trace.jsonl", f"trV_trace_s{seed}", seed,
        "--lambda-update 0.5 --lambda-preserve 0.3 --curriculum difficulty --curriculum-stages 3",
        budget=budget)))
    for arm in ("cors", "trace"):
        for bank, bname in [("dev_legacy", "dev"), ("dev_two_legacy", "two"),
                            ("dev_new", "new"), ("nat_legacy", "nat"),
                            ("nat_new", "natnew"), ("heldout_legacy", "ho")]:
            jobs.append((f"06_E_g2V_{arm}_{bname}.sh",
                         eval_job(arm, f"{ADAPTERS}/trV_{arm}_s{seed}", f"{B}/{bank}.jsonl",
                                  f"g2V_{arm}_{bname}.json")))
    return jobs


def main_jobs(seeds, arms):
    B = "/97/fr/tracealloc/data/banks"
    P = "/97/fr/tracealloc/data/pools"
    jobs = []
    jobs.append(("00_E_base_dev.sh", eval_job("base", "", f"{B}/dev_legacy.jsonl", "g0_base_dev.json")))
    for seed in seeds:
        for arm in arms:
            tag = f"tr_{arm}_s{seed}"
            extra = ""
            if arm == "trace":
                extra = "--lambda-update 0.5 --lambda-preserve 0.3 --curriculum difficulty --curriculum-stages 3"
            jobs.append((f"10_T_{arm}_s{seed}.sh",
                         train_job(arm, f"{P}/{arm}.jsonl", tag, seed, extra)))
            for bank, bname in [("dev_legacy", "dev"), ("heldout_legacy", "ho"),
                                ("dev_two_legacy", "two"), ("dev_new", "new"),
                                ("nat_legacy", "nat"), ("nat_new", "natnew")]:
                jobs.append((f"20_E_{arm}_s{seed}_{bname}.sh",
                             eval_job(arm, f"{ADAPTERS}/{tag}", f"{B}/{bank}.jsonl",
                                      f"tr_{arm}_s{seed}_{bname}.json")))
    return jobs


def gate2(seed=17):
    B = "/97/fr/tracealloc/data/banks"
    P = "/97/fr/tracealloc/data/pools"
    jobs = []
    jobs.append(("05_T_g2b_cors.sh", train_job("cors", f"{P}/cors.jsonl", f"trW_cors_s{seed}", seed)))
    jobs.append(("05_T_g2b_trace.sh", train_job(
        "trace", f"{P}/trace.jsonl", f"trW_trace_s{seed}", seed,
        "--lambda-update 0.5 --lambda-preserve 0.3 --curriculum difficulty --curriculum-stages 3")))
    for arm in ("cors", "trace"):
        for bank, bname in [("dev_legacy", "dev"), ("dev_two_legacy", "two"),
                            ("dev_new", "new"), ("nat_legacy", "nat"),
                            ("nat_new", "natnew")]:
            jobs.append((f"06_E_g2W_{arm}_{bname}.sh",
                         eval_job(arm, f"{ADAPTERS}/trW_{arm}_s{seed}", f"{B}/{bank}.jsonl",
                                  f"g2W_{arm}_{bname}.json")))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pools", "gate1", "gate2", "gate2v", "gate3", "main", "newbank"])
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--seeds", default="17,23,29")
    ap.add_argument("--arms", default="canonical,sym,cf,cors,trace")
    args = ap.parse_args()
    if args.cmd == "pools":
        build_pools()
    elif args.cmd == "gate1":
        write_scripts(gate1(args.seed), "gate1")
    elif args.cmd == "gate2":
        write_scripts(gate2(args.seed), "gate2")
    elif args.cmd == "gate2v":
        write_scripts(gate2v(args.seed), "gate2v")
    elif args.cmd == "gate3":
        write_scripts(phase3(), "gate3")
    elif args.cmd == "main":
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        arms = [x for x in args.arms.split(",") if x.strip()]
        write_scripts(main_jobs(seeds, arms), "main")
    elif args.cmd == "newbank":
        rows = []
        for short in ("ss", "sp", "ed"):
            rows += load_jsonl(os.path.join(DATA, "banks", f"dev_{short}.jsonl"))
        out = os.path.join(DATA, "banks", "dev_new.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(len(rows), "->", out)


if __name__ == "__main__":
    main()
