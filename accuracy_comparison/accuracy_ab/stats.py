# Copyright 2026 AlQuraishi Laboratory
# Copyright 2026 Advanced Micro Devices, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Statistics of one category's comparison, on wide per-unit tables (one row per unit,
seed and sample; a column per metric and `rank_score`): distribution check, paired
endpoints with a target-clustered bootstrap, success rates, and the decision rule.
"""

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from accuracy_ab.categories import CategoryDef

# Floor for the within-unit spread that scales the Wasserstein distance, so that a
# near-deterministic unit cannot turn a negligible change into a huge ratio.
MIN_SPREAD = {"rmsd": 0.1, "irmsd": 0.1, "lrmsd": 0.1, "iRMSD": 0.1, "LRMSD": 0.1}  # Angstrom
MIN_SPREAD_DEFAULT = 0.01  # scores on a 0-1 scale (lDDT, DockQ, TM-score, GDT, lDDT-PLI)


def compare(cand, base, metrics, threshold):
    """Per metric: mean per-unit Wasserstein (W1) distance between candidate and baseline, scaled by within-unit spread."""
    rows, unit_rows = [], []
    common = sorted(set(cand["unit"]) & set(base["unit"]))
    primary = metrics[0]
    base_units = set(base.loc[base[primary].notna(), "unit"]) if primary in base.columns else set()
    cand_units = set(cand.loc[cand[primary].notna(), "unit"]) if primary in cand.columns else set()
    missing = sorted(base_units - cand_units)
    for m in metrics:
        if m not in cand.columns or m not in base.columns:
            continue
        w2 = {}
        for u in common:
            a = cand.loc[cand["unit"] == u, m].dropna()
            b = base.loc[base["unit"] == u, m].dropna()
            if len(a) and len(b):
                w2[u] = wasserstein_distance(a, b)
        if not w2:
            continue
        # Yardstick: the baseline's spread (a collapsed candidate must not shrink it),
        # floored so near-deterministic units cannot blow up the ratio.
        std_b = base[base["unit"].isin(w2)].groupby("unit")[m].std().mean()
        floor = MIN_SPREAD.get(m, MIN_SPREAD_DEFAULT)
        scale = max(std_b if pd.notna(std_b) else 0.0, floor)
        mean_w2 = sum(w2.values()) / len(w2)
        ratio = mean_w2 / scale
        rows.append({
            "metric": m, "n_units": len(w2),
            "cand_mean": cand.loc[cand["unit"].isin(w2), m].mean(),
            "base_mean": base.loc[base["unit"].isin(w2), m].mean(),
            "mean_unit_wasserstein": mean_w2, "within_unit_std": scale,
            "ratio": ratio, "threshold": threshold, "w1_changed": bool(ratio > threshold),
        })
        for u, v in w2.items():
            r = v / scale
            unit_rows.append({"metric": m, "unit": u, "wasserstein": v,
                              "cand_mean": cand.loc[cand["unit"] == u, m].mean(),
                              "base_mean": base.loc[base["unit"] == u, m].mean(),
                              "ratio": r, "flagged": r > threshold})
    return rows, unit_rows, missing


def _scored_keys(df, unit: str, metric: str) -> set:
    """(seed, sample) of the structures of `unit` that have a value for `metric`."""
    if df is None or metric not in df.columns:
        return set()
    d = df[(df["unit"] == unit) & df[metric].notna()]
    return set(zip(d["seed"], d["sample"]))


N_BOOT = 10000
# Prediction structures the scorer could score for the baseline but not for the
# candidate (net of the reverse), as a fraction of the baseline's: above this the
# category is WORSE. Scorer drops are deterministic given the structure, so this is a
# count, not an estimate.
MAX_UNSCORED_FRACTION = 0.02
# Two-sided 97.5% Student t quantiles, df 1..30 (df > 30 -> normal).
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
         2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
         2.052, 2.048, 2.045, 2.042]


def _unit_target(unit) -> str:
    return str(unit).split(":")[0]


def endpoint_decision(effect: float, lo: float, hi: float, margin: float) -> str:
    """
    One decision rule for every endpoint (mean change, top-ranked sample, success
    rates), one-sided because only losses fail:
      WORSE        - the whole 95% interval is below -margin, or the estimate is
                     below -margin and the interval excludes 0
      IMPROVED     - the mirror image above +margin
      PASS         - the interval's lower bound is at or above -margin (non-inferior)
      INCONCLUSIVE - otherwise
    """
    if hi < -margin or (effect < -margin and hi < 0):
        return "WORSE"
    if lo > margin or (effect > margin and lo > 0):
        return "IMPROVED"
    if lo >= -margin:
        return "PASS"
    return "INCONCLUSIVE"


def clustered_endpoint(diffs: dict, margin: float, rng=None, n_boot: int = N_BOOT) -> dict | None:
    """
    diffs: {unit: per-seed differences (candidate - baseline)}. The estimate is the
    mean over units of each unit's mean over seeds. The 95% interval comes from a
    bootstrap that resamples targets, each entering with its units' seed means (all
    interfaces of a target together, so they are not treated as independent
    evidence; seed noise is already inside the per-target means, so seeds are not
    resampled again). With few targets a plain percentile interval is too narrow, so
    its half-widths are scaled by sqrt(n/(n-1)) * t(0.975, n-1) / 1.96. One-sided,
    each bound is a 97.5% bound. Fewer than 2 targets gives no interval.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    units = [u for u in sorted(diffs) if len(diffs[u])]
    if not units:
        return None
    arrays = [np.asarray(diffs[u], float) for u in units]
    effect = float(np.mean([a.mean() for a in arrays]))
    targets = sorted({_unit_target(u) for u in units})
    t_index = {t: i for i, t in enumerate(targets)}
    n_t = len(targets)
    unit_means = np.array([a.mean() for a in arrays])
    member = np.zeros((len(units), n_t))
    for j, u in enumerate(units):
        member[j, t_index[_unit_target(u)]] = 1.0
    target_sums = unit_means @ member                     # (n_targets,)
    units_per_target = member.sum(axis=0)                 # (n_targets,)
    if n_t < 2:
        lo = hi = float("nan")
    else:
        counts = rng.multinomial(n_t, np.full(n_t, 1.0 / n_t), size=n_boot)
        boots = (counts @ target_sums) / (counts @ units_per_target)
        q_lo, q_hi = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
        k = np.sqrt(n_t / (n_t - 1)) * (_T975[n_t - 2] if n_t - 1 <= 30 else 1.96) / 1.96
        # Every endpoint here is a difference of quantities in [0, 1] (lDDT, DockQ,
        # lDDT-PLI, rates), so the change itself lies in [-1, 1].
        lo = max(effect + (q_lo - effect) * k, -1.0)
        hi = min(effect + (q_hi - effect) * k, 1.0)
    return {"effect": effect, "lo": lo, "hi": hi, "margin": margin,
            "n_targets": n_t, "n_units": len(units), "n_pairs": int(sum(len(a) for a in arrays)),
            "verdict": endpoint_decision(effect, lo, hi, margin),
            "significant_loss": bool(hi < 0)}   # NaN bounds compare False -> INCONCLUSIVE


def _values_by_key(df, unit: str, metric: str) -> dict:
    if df is None or metric not in df.columns:
        return {}
    d = df[(df["unit"] == unit) & df[metric].notna()]
    return dict(zip(zip(d["seed"], d["sample"]), d[metric]))


def success_rates(cand, base, category: CategoryDef, margin: float, rng=None, n_boot: int = N_BOOT) -> list[dict]:
    """
    Paired success-rate endpoints, judged with the same clustered bootstrap and rule
    as the mean change (see endpoint_decision):

    - "structures scored": per unit and seed, the fraction of the structures the
      baseline could score that the candidate could score too. A scorer drops a
      structure when it cannot match the ligand or interface to the reference; a
      shortfall means worse structures and would otherwise inflate averages.
    - each success rule of the category (e.g. DockQ >= 0.23): per unit and seed, the
      fraction of the baseline-scored structures that succeed, in each config.
      Structures the candidate could not score count as unsuccessful.

    Rates are averaged over units; each change gets a 95% interval.
    """
    rng = rng if rng is not None else np.random.default_rng(1)
    out = []
    units = sorted(set(base["unit"]))
    if not units:
        return out

    def by_seed(keys):
        groups = {}
        for sd, sm in keys:
            groups.setdefault(sd, []).append((sd, sm))
        return groups

    primary = category.primary
    if primary in base.columns:
        # Structures predicted by both (rows present in both tables after alignment)
        # that one config could score and the other could not. A count, judged
        # against MAX_UNSCORED_FRACTION; the interval is shown for information.
        diffs, lost_units = {}, []
        lost_tot = gained_tot = b_tot = 0
        n_targets = set()
        for u in units:
            b_keys = _scored_keys(base, u, primary)
            if not b_keys:
                continue
            present = set(zip(base.loc[base["unit"] == u, "seed"], base.loc[base["unit"] == u, "sample"]))
            c_keys = _scored_keys(cand, u, primary) & present
            lost, gained = len(b_keys - c_keys), len(c_keys - b_keys)
            lost_tot += lost; gained_tot += gained; b_tot += len(b_keys)
            n_targets.add(_unit_target(u))
            diffs[u] = [(sum(k in c_keys for k in ks) - len(ks)) / len(ks) for ks in by_seed(b_keys).values()]
            if lost:
                lost_units.append(f"{u} {lost}/{len(b_keys)} lost")
        if b_tot:
            net = (gained_tot - lost_tot) / b_tot
            ep = clustered_endpoint(diffs, MAX_UNSCORED_FRACTION, rng, n_boot) or {}
            out.append({"rule": "structures scored", "base_rate": 1.0, "cand_rate": 1.0 + net, "diff": net,
                        "lo": ep.get("lo", float("nan")), "hi": ep.get("hi", float("nan")),
                        "margin": MAX_UNSCORED_FRACTION,
                        "verdict": "WORSE" if net < -MAX_UNSCORED_FRACTION else "PASS",
                        "n_targets": len(n_targets), "significant_loss": lost_tot > 0,
                        "lost": lost_tot, "gained": gained_tot, "detail": ", ".join(lost_units)})

    for rule in category.success_rules:
        label, metric, ok = rule.label, rule.metric, rule.ok
        if metric not in base.columns:
            continue
        diffs, b_rates, c_rates = {}, [], []
        for u in units:
            b_vals = _values_by_key(base, u, metric)
            if not b_vals:
                continue
            c_vals = _values_by_key(cand, u, metric)
            per_seed, b_all, c_all = [], [], []
            for ks in by_seed(b_vals.keys()).values():
                b_frac = sum(ok(b_vals[k]) for k in ks) / len(ks)
                c_frac = sum(ok(c_vals[k]) for k in ks if k in c_vals) / len(ks)   # unscored = unsuccessful
                per_seed.append(c_frac - b_frac)
                b_all.append(b_frac)
                c_all.append(c_frac)
            diffs[u] = per_seed
            b_rates.append(float(np.mean(b_all)))
            c_rates.append(float(np.mean(c_all)))
        ep = clustered_endpoint(diffs, margin, rng, n_boot)
        if ep:
            b, c = float(np.mean(b_rates)), float(np.mean(c_rates))
            out.append({"rule": label, "base_rate": b, "cand_rate": c, "diff": c - b,
                        "lo": ep["lo"], "hi": ep["hi"], "margin": margin, "verdict": ep["verdict"],
                        "n_targets": ep["n_targets"], "significant_loss": ep["significant_loss"], "detail": ""})
    return out


def _paired_blocks(cand, base, metric, seeds=None):
    """
    {unit: [(base_values, cand_values, base_top1, cand_top1) per seed]} for units and
    seeds both runs scored. Baseline and candidate share seeds, so seed s of one run
    is paired with seed s of the other.
    """
    out = {}
    if cand is None or metric not in cand.columns or metric not in base.columns:
        return out
    b_all = base.dropna(subset=[metric])
    c_all = cand.dropna(subset=[metric])
    if seeds is not None:
        b_all = b_all[b_all["seed"].isin(seeds)]
        c_all = c_all[c_all["seed"].isin(seeds)]
    bg = {k: g for k, g in b_all.groupby(["unit", "seed"])}
    cg = {k: g for k, g in c_all.groupby(["unit", "seed"])}
    b_full = {k: g for k, g in base.groupby(["unit", "seed"])}
    c_full = {k: g for k, g in cand.groupby(["unit", "seed"])}
    for (u, sd) in sorted(set(bg) & set(cg)):
        b, c = bg[(u, sd)], cg[(u, sd)]

        def top1(g_all):
            # The top-ranked sample among everything the config predicted; if that
            # sample could not be scored, top-1 is NaN (handled as unknown, not
            # replaced by the next-ranked sample).
            r = g_all["rank_score"]
            if not r.notna().any():
                return float("nan")
            best = g_all.loc[r.idxmax()]
            return float(best[metric]) if best[metric] == best[metric] else float("nan")

        out.setdefault(u, []).append((b[metric].to_numpy(float), c[metric].to_numpy(float),
                                      top1(b_full[(u, sd)]), top1(c_full[(u, sd)])))
    return out


def _w1(a, b):
    if len(a) == len(b):
        return float(np.mean(np.abs(np.sort(a) - np.sort(b))))
    return float(wasserstein_distance(a, b))


def paired_tests(cand, base, metric, margin, alpha=0.05, n_perm=2000, n_boot=N_BOOT, seeds=None, seed=0):
    """
    Statistics that use the seed pairing between baseline and candidate.

    - mean endpoint (primary): per unit and seed, the change in the metric averaged
      over samples; estimate, 95% clustered bootstrap interval (targets, then seeds)
      and verdict from endpoint_decision.
    - top-1 endpoint (reported, does not gate): the same on the top-ranked sample per
      seed, with the same bootstrap and the same rule, so the two are comparable.
      ci_width_ratio = top-1 interval width / mean interval width.
    - p_mean: sign-flip permutation p-value of the mean change, flipping whole
      targets (informational).
    - p_w1: permutation p-value of the mean per-unit Wasserstein distance, swapping
      baseline and candidate per unit and seed (informational).
    """
    blocks = _paired_blocks(cand, base, metric, seeds)
    if not blocks:
        return None
    rng = np.random.default_rng(seed)
    units = sorted(blocks)
    diffs = {u: [c.mean() - b.mean() for b, c, _, _ in blocks[u]] for u in units}
    mean_ep = clustered_endpoint(diffs, margin, rng, n_boot)

    # Top-1: if one arm's top-ranked sample could not be scored, it counts as the
    # worst possible score (0 for these 0-1 metrics); if neither could, the seed is skipped.
    top_diffs, top_unscored = {}, {"base": 0, "cand": 0}
    for u in units:
        t = []
        for _, _, bt, ct in blocks[u]:
            b_ok, c_ok = np.isfinite(bt), np.isfinite(ct)
            top_unscored["base"] += int(not b_ok)
            top_unscored["cand"] += int(not c_ok)
            if b_ok or c_ok:
                t.append((ct if c_ok else 0.0) - (bt if b_ok else 0.0))
        if t:
            top_diffs[u] = t
    top_ep = clustered_endpoint(top_diffs, margin, rng, n_boot) if top_diffs else None

    # Sign-flip permutation over targets.
    per_unit_mean = {u: float(np.mean(diffs[u])) for u in units}
    targets = sorted({_unit_target(u) for u in units})
    contrib = np.array([sum(per_unit_mean[u] for u in units if _unit_target(u) == t) for t in targets]) / len(units)
    obs = abs(float(contrib.sum()))
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(targets)))
    null = np.abs(flips @ contrib)
    p_mean = float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm))

    # Paired permutation test of the mean per-unit W1: swap whole seed blocks.
    def mean_w1(swaps):
        tot = 0.0
        for ui, u in enumerate(units):
            bs, cs = [], []
            for si, (b, c, _, _) in enumerate(blocks[u]):
                if swaps is not None and swaps[ui][si]:
                    b, c = c, b
                bs.append(b); cs.append(c)
            tot += _w1(np.concatenate(cs), np.concatenate(bs))
        return tot / len(units)
    w_obs = mean_w1(None)
    n_w = min(n_perm, 1000)
    w_null = np.array([mean_w1([rng.random(len(blocks[u])) < 0.5 for u in units]) for _ in range(n_w)])
    p_w1 = float((1 + np.sum(w_null >= w_obs - 1e-12)) / (1 + n_w))

    nan = float("nan")
    width = mean_ep["hi"] - mean_ep["lo"]
    return {"metric": metric, "margin": margin,
            "n_targets": mean_ep["n_targets"], "n_units": mean_ep["n_units"], "n_pairs": mean_ep["n_pairs"],
            "effect": mean_ep["effect"], "effect_lo": mean_ep["lo"], "effect_hi": mean_ep["hi"],
            "paired_verdict": mean_ep["verdict"], "significant_loss": mean_ep["significant_loss"],
            "identical": bool(all(np.array_equal(b, c) for u in units for b, c, _, _ in blocks[u])),
            "p_mean": p_mean, "mean_w1": w_obs, "p_w1": p_w1,
            "top1_effect": top_ep["effect"] if top_ep else nan,
            "top1_lo": top_ep["lo"] if top_ep else nan, "top1_hi": top_ep["hi"] if top_ep else nan,
            "top1_verdict": top_ep["verdict"] if top_ep else "NO DATA",
            "ci_width_ratio": ((top_ep["hi"] - top_ep["lo"]) / width) if top_ep and width > 0 else nan,
            "top1_unscored_base": top_unscored["base"], "top1_unscored_cand": top_unscored["cand"]}
