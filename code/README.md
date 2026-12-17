# Certified counterfactual traces

A budget matched study of supervision for constructive reasoning over six
families with exact solvers.  The supervision is the construction, so the
training objective is the plain token cross entropy

    L = sum over views and target tokens of CE / total target tokens

and every arm is the same code path with a different pool.  The pool is
built from solver certified edits, change, preserve and action, rendered as a
work first target, and deduplicated by a content hash of the prompt.

The paper's claims and the arms that support them.

    main contrast      canonical vs symmetry pool vs counterfactual pool vs mixed
    specification    counterfactual pool vs mixed (the mixing ratio question)
    rejected variants  masked objective, update only, lambda 4, curriculum, sparse
    allocation         failure mined pool vs uniform pool of the same roots

## Layout

    python/envs/        six families, solvers, edits, masks, samplers, pool builders
    python/train/       train_alloc.py (LoRA SFT, budget stop, optional masked terms)
    python/eval/        eval_bank.py (greedy decode, parse, accuracy, row and trace)
    python/run/         iterate.py (queue scheduler), make_campaign.py, make_alloc_pool.py
    python/report/      analyze_results.py (tables, McNemar, clustered bootstrap, TOST)
    python/tests/       test_envs.py (Gate 0)
    data/train/         pool.jsonl, the full six family pool
    data/pools/         canonical, sym, cf, cors, trace, sparse, alloc_fail, alloc_rand, canrep
    data/banks/         dev, heldout, two field, new family dev, natural banks
    data/mining/        the mining bank used by the allocation probe
    analysis/           Apples diagnosis, split audit, checkpoint provenance
    latex/              the manuscript, single tex plus tables and refs
    results/            every pulled result JSON and iterate.log

## Local commands

    python python/envs/build_pools.py --out data
    python python/envs/make_mining.py
    python python/envs/alloc_pool.py --probe results/gP_cors_mine.json --kind fail \
        --out data/pools/alloc_fail.jsonl
    python python/envs/alloc_pool.py --probe results/gP_cors_mine.json --kind random \
        --out data/pools/alloc_rand.jsonl
    python python/tests/test_envs.py
    python python/report/analyze_results.py
    python python/report/diagnose_apples.py
    python python/report/make_paper_figures.py

## Server commands

Interpreter is `python3` on the server, never `python`.  Dependencies come
from the shared staging directory, code lives on /97 and adapters on /98
because /97 is nearly full.

    export PYTHONPATH=/home/fr/scaler-aij/research_next_20261201_staging/training_deps:/97/fr/tracealloc/python/envs
    export TOKENIZERS_PARALLELISM=false
    cd /97/fr/tracealloc

    # one pool, token matched, continuing from the frozen adapter L
    python3 python/train/train_alloc.py --pool data/pools/cors.jsonl \
        --out /98/fr_orbit_x_v2/tracealloc_runs --tag trW_cors_s17 \
        --seed 17 --batch 2 --accum 8 --lr 1e-5 \
        --budget-target-tokens 1200000 --epochs 3 \
        --adapter /raid/fr_codex_scaler_next_20261202/frontier_balance_v1/paired_order_v2/seed17_L/checkpoints/final

    # the masked variant: same pool, one extra term
    python3 python/train/train_alloc.py --pool data/pools/cors.jsonl \
        --out /98/fr_orbit_x_v2/tracealloc_runs --tag trM_masked_s17 \
        --seed 17 --batch 2 --accum 8 --lr 1e-5 \
        --budget-target-tokens 1200000 --epochs 3 \
        --adapter /raid/fr_codex_scaler_next_20261202/frontier_balance_v1/paired_order_v2/seed17_L/checkpoints/final \
        --lambda-update 0.5 --lambda-preserve 0.3

    # the curriculum variant
    python3 python/train/train_alloc.py --pool data/pools/trace.jsonl \
        --out /98/fr_orbit_x_v2/tracealloc_runs --tag trC_cur_s17 \
        --seed 17 --batch 2 --accum 8 --lr 1e-5 \
        --budget-target-tokens 1200000 --epochs 3 \
        --adapter /raid/fr_codex_scaler_next_20261202/frontier_balance_v1/paired_order_v2/seed17_L/checkpoints/final \
        --curriculum difficulty --curriculum-stages 3


    # repetition control: the 204 canonical views repeated to 1088 rows, the row
    # count of the mixed pool, run at 1.2M and 2.4M tokens for seeds 17, 23, 29
    python3 python/data/build_canonical_repeat.py
    bash python/run/scaling/chain.sh <gpu> python/run/scaling/jobs_rep_s17.txt

    # budget scaling, 0.6M and 2.4M tokens, seed 17
    python3 python/train/train_alloc.py --pool data/pools/canonical.jsonl         --out /98/fr_orbit_x_v2/tracealloc_runs --tag sc_canonical_b600_s17         --seed 17 --batch 2 --accum 8 --lr 1e-5         --budget-target-tokens 600000         --adapter /raid/fr_codex_scaler_next_20261202/frontier_balance_v1/paired_order_v2/seed17_L/checkpoints/final
    python3 python/train/train_alloc.py --pool data/pools/cors.jsonl         --out /98/fr_orbit_x_v2/tracealloc_runs --tag sc_cors_b2400_s17         --seed 17 --batch 2 --accum 8 --lr 1e-5         --budget-target-tokens 2400000         --adapter /raid/fr_codex_scaler_next_20261202/frontier_balance_v1/paired_order_v2/seed17_L/checkpoints/final

    # evaluation, one bank per run
    python3 python/eval/eval_bank.py \
        --adapter /98/fr_orbit_x_v2/tracealloc_runs/trW_cors_s17/adapter \
        --bank data/banks/dev_legacy.jsonl --batch 8 \
        --out /97/fr/tracealloc/results/g2W_cors_dev.json

    # full trace dump of one family, feeds the trace consistency table
    python3 python/eval/eval_bank.py \
        --adapter /98/fr_orbit_x_v2/tracealloc_runs/trW_cors_s17/adapter \
        --bank data/banks/dev_legacy.jsonl \
        --family '632_A. Grandma Laura and Apples' \
        --max-new 1024 --text-chars 6000 --batch 8 \
        --out /97/fr/tracealloc/results/apples_cors.json

Campaign jobs are written to `/97/fr/tracealloc/queue/pending` and driven by
`python/run/iterate.py`, one job per free GPU, which also pulls finished
JSONs and retries a device fault once with `--batch 4`.

GPU rules: never GPU 0, GPU 2 is excluded because it reproducibly raises
`CUBLAS_STATUS_NOT_SUPPORTED` on real runs, one job per GPU, and jobs owned
by other users are never touched.

## Arms and seeds

Every arm consumes `--budget-target-tokens 1200000` non padding target
tokens and stops on the token count, not on the epoch, so pools of different
sizes are compared at equal supervision.  The key arms run on seeds 17, 23
and 29.  The frozen adapter L is never trained in this study, it is the
initialization that every arm continues from.

    trW_canonical_s*   the canonical pool, 204 identity views
    trW_sym_s*         the symmetry pool, 204 identity plus 525 symmetry views
    trW_cf_s*          the counterfactual pool, 204 identity plus 359 change views
    trW_cors_s*        the mixed pool, the construction of the paper
    trA_F_s17          failure selected pool, the allocation arm
    trA_N_s17          uniform pool of the same size, the allocation control
    trM_masked_s17     masked terms on the mixed pool
    trU_update_s17     update only weight
    trX_w4_s17         update weight at 4
    trC_cur_s17        difficulty curriculum
    trR_sparse_s17     three views per root, sparse pool

## Banks

    dev_legacy      single field edits of the development roots, 288 rows
    heldout_legacy  single field edits of held-out roots, 288 rows
    dev_two_legacy  two field edits, 288 rows
    dev_new          single field edits of the three new families, 108 rows
    nat_legacy       natural prompts, 144 rows
    nat_new          natural prompts of the new families, 36 rows

Evaluation reports family macro accuracy, exact McNemar on aligned records, a
root clustered bootstrap with ten thousand resamples and a TOST at a two point
margin.  A result file whose rows carry no gold is invalid and is skipped by
the table generator.

## Gates

Gate 0 `python/tests/test_envs.py`: solver against brute force, edit
certificates, determinism and pool mask integrity over all six families.
Gate 1: `eval_bank.py` reproduces the shipped v1 numbers on the shipped
bank.  Then the budget matched comparisons in `results/`.
