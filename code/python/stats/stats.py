"""Root-clustered bootstrap and paired tests for the TRACE-ALLOC evaluation.

All functions are pure numpy and deterministic given the ``seed`` argument.
The unit of resampling is the ROOT (``root_id``), never the instance, because
edited instances derived from the same root share their solver trace and their
prompt skeleton and are therefore not independent.

Row conventions (compatible with eval_unified.py results and with the older
cf_eval.py / orbit_eval_v2.py JSONs):
  * each row is a dict;
  * the cluster key defaults to ``root_id`` and falls back to
    ``parent_record_id`` / ``parent_id`` / the row key itself;
  * the row key defaults to ``row_key`` and falls back to ``record_id`` /
    ``instance_id`` / ``id``;
  * the scored value defaults to ``ok`` (0/1 int).

Accuracy-scale convention: percentages (0-100), matching analyze_noninf.py and
analyze_vista.py in tools/.
"""
import math
import warnings

import numpy as np

KEY_FALLBACKS = ("row_key", "record_id", "instance_id", "id")
CLUSTER_FALLBACKS = ("root_id", "parent_record_id", "parent_id")
VALUE_FALLBACKS = ("ok",)


class StatsError(ValueError):
    """Raised when the inputs cannot support the requested statistic."""


def _first_present(row, names, explicit=None):
    if explicit is not None and explicit in row:
        return row[explicit]
    for n in names:
        if n in row and row[n] is not None:
            return row[n]
    return None


def row_key_of(row, key=None):
    k = _first_present(row, KEY_FALLBACKS, key)
    if k is None:
        raise StatsError(f"row has no key field (tried {key}, {KEY_FALLBACKS})")
    return k


def cluster_of(row, key="root_id"):
    if key is not None and row.get(key) is not None:
        return row[key]
    for n in CLUSTER_FALLBACKS:
        if row.get(n) is not None:
            return row[n]
    # singleton cluster: the row is its own root
    return "__row__" + str(row_key_of(row))


def value_of(row, value="ok"):
    v = _first_present(row, VALUE_FALLBACKS, value)
    if v is None:
        raise StatsError(f"row {row_key_of(row)!r} has no value field {value!r}")
    return float(v)


def family_of(row, family_field="family"):
    return row.get(family_field, "__all__")


def align_pairs(rows_a, rows_b, key=None, value="ok", family_field="family"):
    """Join two result lists on the row key.  Returns aligned tuples
    (cluster, family, va, vb).  Rows present in only one side are dropped and
    counted.  Raises StatsError when nothing is shared."""
    a_by_key = {}
    for r in rows_a:
        a_by_key[row_key_of(r, key)] = r
    out, only_b = [], 0
    seen = set()
    for r in rows_b:
        k = row_key_of(r, key)
        seen.add(k)
        if k in a_by_key:
            ra = a_by_key[k]
            out.append((cluster_of(ra, "root_id"), family_of(ra, family_field),
                        value_of(ra, value), value_of(r, value)))
        else:
            only_b += 1
    only_a = len(a_by_key) - (len(seen) - only_b)
    if not out:
        raise StatsError("rows_a and rows_b share no row keys")
    return out, {"paired": len(out), "only_a": max(0, only_a), "only_b": only_b}


def _macro_from_acc(acc_by_family, scale):
    vals = [v for v in acc_by_family.values() if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return float("nan")
    return scale * sum(vals) / len(vals)


def macro_accuracy(rows, value="ok", family_field="family", scale=100.0):
    fams = {}
    for r in rows:
        fams.setdefault(family_of(r, family_field), []).append(value_of(r, value))
    acc = {f: (sum(v) / len(v) if v else float("nan")) for f, v in fams.items()}
    return _macro_from_acc(acc, scale)


def worst_family_accuracy(rows, value="ok", family_field="family", scale=100.0):
    fams = {}
    for r in rows:
        fams.setdefault(family_of(r, family_field), []).append(value_of(r, value))
    acc = [sum(v) / len(v) for v in fams.values() if v]
    if not acc:
        return float("nan")
    return scale * min(acc)


def overall_accuracy(rows, value="ok", scale=100.0):
    vals = [value_of(r, value) for r in rows]
    if not vals:
        return float("nan")
    return scale * sum(vals) / len(vals)


def _root_family_table(aligned, want_b):
    """aligned: list of (cluster, family, va[, vb]).  Returns
    roots: sorted list of cluster ids
    fam_of_root: dict cluster -> family (first family seen; mixed-family roots
      contribute to each of their families through the per (root, family) sums)
    S, C: dicts family -> (arrays over roots of value sums and counts)
    """
    roots = []
    root_idx = {}
    pairs = {}  # (root, family) -> [sum, count]
    fam_of_root = {}
    for tup in aligned:
        cluster, fam = tup[0], tup[1]
        va = tup[2]
        vb = tup[3] if want_b else None
        if cluster not in root_idx:
            root_idx[cluster] = len(roots)
            roots.append(cluster)
            fam_of_root[cluster] = fam
        cell = pairs.setdefault((cluster, fam), [0.0, 0.0, 0.0, 0.0])
        cell[0] += va
        cell[1] += 1.0
        if want_b:
            cell[2] += vb
            cell[3] += 1.0
    fams = sorted({f for (_, f) in pairs})
    fam_idx = {f: i for i, f in enumerate(fams)}
    n_roots, n_fams = len(roots), len(fams)
    Sa = np.zeros((n_roots, n_fams))
    Ca = np.zeros((n_roots, n_fams))
    Sb = np.zeros((n_roots, n_fams))
    for (cluster, fam), cell in pairs.items():
        r = root_idx[cluster]
        f = fam_idx[fam]
        Sa[r, f] += cell[0]
        Ca[r, f] += cell[1]
        if want_b:
            Sb[r, f] += cell[2]
    return roots, fams, Sa, Ca, Sb


def _stat_from_family_accs(stat, acc_a, acc_b, scale):
    def pick(acc):
        vals = [v for v in acc if not math.isnan(v)]
        return vals

    if stat in ("macro_a", "macro_b"):
        return _macro_from_acc({i: v for i, v in enumerate(acc_a if stat == "macro_a" else acc_b)}, scale)
    if stat == "macro_diff":
        d = {i: (acc_b[i] - acc_a[i]) for i in range(len(acc_a))
             if not math.isnan(acc_a[i]) and not math.isnan(acc_b[i])}
        if not d:
            return float("nan")
        return scale * sum(d.values()) / len(d)
    if stat in ("worst_family_a", "worst_family_b"):
        vals = pick(acc_a if stat == "worst_family_a" else acc_b)
        return scale * min(vals) if vals else float("nan")
    if stat == "worst_family_diff":
        d = [acc_b[i] - acc_a[i] for i in range(len(acc_a))
             if not math.isnan(acc_a[i]) and not math.isnan(acc_b[i])]
        return scale * min(d) if d else float("nan")
    if stat in ("overall_a", "overall_b"):
        raise StatsError("overall_* stats are handled separately")
    raise StatsError(f"unknown stat {stat!r}")


_ONE_SAMPLE = ("macro_a", "worst_family_a", "overall_a")
_TWO_SAMPLE = ("macro_diff", "worst_family_diff", "macro_b", "worst_family_b", "overall_b", "overall_diff")


def clustered_bootstrap(rows_a, rows_b=None, key="root_id", reps=10000,
                        stat="macro_diff", seed=0, value="ok",
                        family_field="family", scale=100.0, chunk=256):
    """Cluster (root) bootstrap of a statistic computed on two paired samples.

    Resamples ROOTS with replacement; every instance of a sampled root enters
    the replicate.  ``rows_b=None`` is allowed for the one-sample statistics
    ``macro_a`` / ``worst_family_a`` / ``overall_a``.

    Returns a dict with:
      point    : statistic on the observed rows (same definition as bootstrap)
      ci95     : [2.5, 97.5] percentiles of the bootstrap distribution
      boot_mean, boot_se, reps, n_roots, n_rows, stat, scale, samples
    """
    if stat in _TWO_SAMPLE and rows_b is None:
        raise StatsError(f"stat={stat!r} requires rows_b")
    if stat in _ONE_SAMPLE and rows_b is not None:
        rows_b = None  # one-sample stats ignore b silently
    if stat == "macro_diff":
        pass
    two = rows_b is not None

    if two:
        aligned, info = align_pairs(rows_a, rows_b, value=value, family_field=family_field)
        tuples = aligned
    else:
        tuples = [(cluster_of(r, key), family_of(r, family_field), value_of(r, value))
                  for r in rows_a]
        info = {"n_rows": len(tuples)}
    if not tuples:
        raise StatsError("empty input rows")

    roots, fams, Sa, Ca, Sb = _root_family_table(tuples, want_b=two)
    n_roots, n_fams = len(roots), len(fams)

    # ---- point estimate on observed data ----
    if stat == "overall_a":
        point = scale * Sa.sum() / Ca.sum() if Ca.sum() else float("nan")
    elif stat == "overall_b":
        point = scale * Sb.sum() / Ca.sum() if Ca.sum() else float("nan")
    elif stat == "overall_diff":
        point = scale * (Sb.sum() - Sa.sum()) / Ca.sum() if Ca.sum() else float("nan")
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            acc_a = np.where(Ca.sum(axis=0) > 0, Sa.sum(axis=0) / np.maximum(Ca.sum(axis=0), 1e-12), np.nan)
            acc_b = np.where(Ca.sum(axis=0) > 0, Sb.sum(axis=0) / np.maximum(Ca.sum(axis=0), 1e-12), np.nan) if two else None
        if stat in ("macro_a", "worst_family_a"):
            point = _stat_from_family_accs(stat, acc_a, None, scale)
        else:
            point = _stat_from_family_accs(stat, acc_a, acc_b, scale)

    # ---- bootstrap over roots ----
    rng = np.random.default_rng(seed)
    vals = np.empty(reps, dtype=np.float64)
    done = 0
    warn_ctx = warnings.catch_warnings()
    warn_ctx.__enter__()
    warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices in nanmean/nanmin
    while done < reps:
        m = min(chunk, reps - done)
        idx = rng.integers(0, n_roots, size=(m, n_roots))
        ca = Ca[idx].sum(axis=1)  # (m, F)
        sa = Sa[idx].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            acc_a_b = np.where(ca > 0, sa / np.where(ca > 0, ca, 1.0), np.nan)
            if two:
                sb = Sb[idx].sum(axis=1)
                acc_b_b = np.where(ca > 0, sb / np.where(ca > 0, ca, 1.0), np.nan)
            if stat == "overall_a":
                tot_c = Ca[idx].sum(axis=(1, 2))
                tot_s = Sa[idx].sum(axis=(1, 2))
                v = scale * np.where(tot_c > 0, tot_s / np.maximum(tot_c, 1e-12), np.nan)
            elif stat == "overall_b":
                tot_c = Ca[idx].sum(axis=(1, 2))
                tot_s = Sb[idx].sum(axis=(1, 2))
                v = scale * np.where(tot_c > 0, tot_s / np.maximum(tot_c, 1e-12), np.nan)
            elif stat == "overall_diff":
                tot_c = Ca[idx].sum(axis=(1, 2))
                v = scale * np.where(tot_c > 0, (Sb[idx].sum(axis=(1, 2)) - Sa[idx].sum(axis=(1, 2))) / np.maximum(tot_c, 1e-12), np.nan)
            elif stat in ("macro_a", "macro_b"):
                acc = acc_a_b if stat == "macro_a" or not two else acc_b_b
                v = scale * np.nanmean(np.where(np.isnan(acc), np.nan, acc), axis=1)
            elif stat == "macro_diff":
                d = acc_b_b - acc_a_b
                v = scale * np.nanmean(d, axis=1)
            elif stat in ("worst_family_a", "worst_family_b"):
                acc = acc_a_b if stat == "worst_family_a" or not two else acc_b_b
                v = scale * np.nanmin(acc, axis=1)
            elif stat == "worst_family_diff":
                v = scale * np.nanmin(acc_b_b - acc_a_b, axis=1)
            else:
                raise StatsError(f"unknown stat {stat!r}")
        vals[done:done + m] = v
        done += m
    warn_ctx.__exit__(None, None, None)

    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        raise StatsError("bootstrap produced no finite replicates")
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return {
        "point": float(point),
        "ci95": [float(lo), float(hi)],
        "boot_mean": float(np.mean(finite)),
        "boot_se": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
        "reps": int(reps),
        "finite_reps": int(finite.size),
        "n_roots": n_roots,
        "n_rows": len(tuples),
        "n_families": n_fams,
        "stat": stat,
        "scale": scale,
        "seed": int(seed),
        "align_info": info,
        "samples": vals,
    }


def _exact_binomial_two_sided(n01, n10):
    n = n01 + n10
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(n01, n10) + 1))
    return min(1.0, 2.0 * tail / (2.0 ** n))


def mcnemar_paired(rows_a, rows_b, key=None, value="ok", family_field="family"):
    """Exact McNemar test on rows paired by row key.  a=reference, b=comparison.
    n01 counts a wrong / b right; n10 counts a right / b wrong."""
    aligned, info = align_pairs(rows_a, rows_b, key=key, value=value, family_field=family_field)
    n01 = sum(1 for (_, _, va, vb) in aligned if va == 0 and vb == 1)
    n10 = sum(1 for (_, _, va, vb) in aligned if va == 1 and vb == 0)
    n = len(aligned)
    delta = 100.0 * sum(vb - va for (_, _, va, vb) in aligned) / n if n else float("nan")
    p = _exact_binomial_two_sided(n01, n10)
    return {"n": n, "n01": int(n01), "n10": int(n10),
            "delta_pp": float(delta), "p": float(p), "align_info": info}


def paired_sign_test(rows_a, rows_b, key=None, value="ok", family_field="family"):
    """Exact two-sided sign test on the paired per-instance differences."""
    aligned, info = align_pairs(rows_a, rows_b, key=key, value=value, family_field=family_field)
    n_pos = sum(1 for (_, _, va, vb) in aligned if vb > va)
    n_neg = sum(1 for (_, _, va, vb) in aligned if vb < va)
    p = _exact_binomial_two_sided(n_neg, n_pos)
    return {"n": len(aligned), "n_pos": int(n_pos), "n_neg": int(n_neg),
            "p": float(p), "align_info": info}


def holm(pvalues):
    """Holm step-down adjusted p-values.  Input: sequence of raw p-values.
    Output: list of adjusted p-values in the ORIGINAL order, monotone in the
    sorted order, clipped to [0, 1]."""
    p = [float(x) for x in pvalues]
    n = len(p)
    order = sorted(range(n), key=lambda i: p[i])
    adj_sorted = []
    running = 0.0
    for rank, i in enumerate(order):
        val = (n - rank) * p[i]
        running = max(running, val)
        adj_sorted.append(min(1.0, running))
    out = [0.0] * n
    for rank, i in enumerate(order):
        out[i] = adj_sorted[rank]
    return out


def tost(rows_a, rows_b, margin=2.0, key="root_id", reps=10000, seed=0,
        stat="macro_diff", value="ok", family_field="family", alpha=0.05,
        scale=100.0):
    """Two one-sided tests on the root-clustered bootstrap distribution of
    ``stat`` (b minus a, percentage points).  Prespecified non-inferiority
    margin (default 2 points).

    H0_lo: delta <= -margin  (one-sided p = bootstrap mass at or below -margin)
    H0_hi: delta >= +margin  (one-sided p = bootstrap mass at or above +margin)

    Returns dict with delta (point estimate), ci95 (two-sided 95 percentile
    interval), lower95 / upper95 (one-sided 95% bounds, i.e. the 5th and 95th
    percentiles), p_noninferior, p_nonsuperior, noninferior (lower95 > -margin),
    equivalent (noninferior and upper95 < margin), margin, alpha.
    """
    boot = clustered_bootstrap(rows_a, rows_b, key=key, reps=reps, stat=stat,
                               seed=seed, value=value, family_field=family_field,
                               scale=scale)
    s = boot["samples"]
    finite = s[np.isfinite(s)]
    p_lo = float(np.mean(finite <= -margin))
    p_hi = float(np.mean(finite >= margin))
    lower95 = float(np.percentile(finite, 100.0 * alpha))
    upper95 = float(np.percentile(finite, 100.0 * (1.0 - alpha)))
    return {
        "stat": stat,
        "delta": boot["point"],
        "ci95": boot["ci95"],
        "lower95": lower95,
        "upper95": upper95,
        "margin": float(margin),
        "alpha": float(alpha),
        "p_noninferior": p_lo,
        "p_nonsuperior": p_hi,
        "noninferior": bool(lower95 > -margin),
        "equivalent": bool(lower95 > -margin and upper95 < margin),
        "reps": boot["reps"],
        "n_roots": boot["n_roots"],
        "n_rows": boot["n_rows"],
        "seed": int(seed),
    }
