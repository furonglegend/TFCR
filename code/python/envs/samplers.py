"""Fresh instance samplers for the three legacy families.

The shipped pools ship roots but not a generator, and the failure allocation
needs instances that belong to no development, held-out or natural bank.  The
samplers here reproduce the observed ranges of the shipped roots, Gifts with
two near constant stacks, Apples with an even price and a buyer list, Social
Network with a small id alphabet and a cache size, and every instance is
checked with the family solver before it leaves this module.  The three new
families already expose a sampler and are re-exported so one call covers all
six.
"""
import random
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import families as legacy  # noqa: E402
import new_families as nf  # noqa: E402
import registry as reg  # noqa: E402


def sample_gift(rng):
    n = rng.choice([8, 10, 12, 16])
    base_a = rng.randint(3800, 9400)
    base_b = rng.randint(2400, 8000)
    a = [base_a + rng.randint(-60, 60) for _ in range(n)]
    b = [base_b + rng.randint(-60, 60) for _ in range(n)]
    return {"a": a, "b": b, "n": n}


def sample_apple(rng):
    n = rng.choice([8, 12, 16])
    p = 2 * rng.randint(190, 1080)
    buyers = [rng.choice(["half", "halfplus"]) for _ in range(n)]
    return {"buyers": buyers, "n": n, "p": p}


def sample_social(rng):
    n = rng.choice([8, 12, 16])
    k = rng.randint(1, 9)
    alphabet = [rng.randint(100, 9999) for _ in range(rng.randint(3, 11))]
    ids = [rng.choice(alphabet) for _ in range(n)]
    return {"ids": ids, "k": k, "n": n}


def sample(family, rng, n_items=None):
    if family == legacy.GIFT:
        return sample_gift(rng)
    if family == legacy.APPLE:
        return sample_apple(rng)
    if family == legacy.SOCIAL:
        return sample_social(rng)
    return nf.sample(family, rng, n_items=n_items)


def valid(family, x):
    """Reject instances that the solver cannot certify or that duplicate rows
    in a way the renderer cannot express."""
    try:
        t = reg.solve(family, x)
    except Exception:
        return False
    if not isinstance(t, dict) or "work" not in t or "answer" not in t:
        return False
    if not t["work"]:
        return False
    if family == legacy.SOCIAL:
        if len(x["ids"]) != x["n"] or x["k"] < 1:
            return False
    if family == legacy.GIFT and x.get("n") != len(x["a"]):
        return False
    if family == legacy.APPLE and x.get("n") != len(x["buyers"]):
        return False
    if family == legacy.APPLE and x["p"] % 2 != 0:
        return False
    return True


def main():
    rng = random.Random(11)
    for family in reg.ALL:
        n_ok = 0
        lens = []
        for _ in range(200):
            x = sample(family, rng)
            if not valid(family, x):
                continue
            t = reg.solve(family, x)
            lens.append(len(reg.target_text(t)))
            n_ok += 1
        print("%-40s ok %3d/200  target chars mean %.0f min %d max %d"
              % (family, n_ok, sum(lens) / max(1, len(lens)), min(lens), max(lens)))


if __name__ == "__main__":
    main()
