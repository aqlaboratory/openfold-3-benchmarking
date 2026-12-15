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

"""Sensitivity: how well each statistic separates known-bad from harmless changes."""

import itertools
from pathlib import Path

import pandas as pd

from accuracy_ab.analyze import PASSING_OUTCOMES, Arm, align_predicted, category_verdict
from accuracy_ab.categories import Categories
from accuracy_ab.stats import N_BOOT, compare, paired_tests, success_rates

METHODS = [
    ("w1_ratio", "W1 ratio > threshold"),
    ("w1_perm", "W1 permutation p < 0.05"),
    ("paired", "Mean change WORSE"),
    ("top1", "Top-ranked sample WORSE (same rule)"),
    ("worse", "Outcome WORSE"),
    ("not_pass", "Outcome not PASS"),
]


def sensitivity(args, arms: dict[str, Arm], categories: Categories) -> int:
    """
    For every candidate in a run (harmless changes and known-bad changes alike),
    compute each statistic on all seeds and on every subset of `--subset-size`
    seeds, and record how often it flags the category. Known-bad changes should be
    flagged; harmless changes should not. arms: the baseline, harmless and damaged
    arms by name; categories with any calibration already applied.
    """
    out_dir = Path(args.out_dir)
    harmless = [x.strip() for x in args.harmless.split(",") if x.strip()]
    damaged = [x.strip() for x in args.damaged.split(",") if x.strip()]
    base = arms[args.baseline]
    base_tables = base.tables
    seeds_all = sorted({int(x) for df, _, _ in base_tables.values() for x in df["seed"].unique()})
    subsets = [None] + [list(c) for c in itertools.combinations(seeds_all, args.subset_size)]

    recs = []
    for cand_name in harmless + damaged:
        kind = "harmless" if cand_name in harmless else "known-bad"
        cand_arm = arms[cand_name]
        for cat, (base_full, primary, metrics) in sorted(base_tables.items()):
            category = categories[cat]
            thr, smargin, emargin = category.ratio_threshold, category.success_margin, category.equivalence_margin
            base_df, cand_df, rel = align_predicted(base_full, cand_arm.tables.get(cat, (None,))[0],
                                                    base.predicted, cand_arm.predicted, cat)
            shift = float("nan")
            for sub in subsets:
                b = base_df if sub is None else base_df[base_df["seed"].isin(sub)]
                cdf = None if cand_df is None else (cand_df if sub is None else cand_df[cand_df["seed"].isin(sub)])
                if cdf is not None and len(cdf):
                    rows, _, missing = compare(cdf, b, [primary], thr)
                    paired = paired_tests(cdf, b, primary, emargin, n_perm=1000,
                                          n_boot=N_BOOT if sub is None else 2000)
                else:
                    rows, missing, paired = [], sorted(set(b.loc[b[primary].notna(), "unit"])), None
                succ = success_rates(cdf, b, category, smargin)
                if sub is None and paired:
                    shift = paired["effect"]   # paired change on all seeds
                p = next((r for r in rows if r["metric"] == primary), None)
                outcome = category_verdict(rows, primary, missing, succ, paired, rel, category.min_targets)
                flags = {
                    "w1_ratio": bool(p is None or p["ratio"] > thr),
                    "w1_perm": bool(paired is None or paired["p_w1"] < 0.05),
                    "paired": bool(paired is None or paired["paired_verdict"] == "WORSE"),
                    "top1": bool(paired is None or paired["top1_verdict"] == "WORSE"),
                    "worse": outcome == "WORSE",
                    "not_pass": outcome not in PASSING_OUTCOMES,
                }
                recs.append({"candidate": cand_name, "kind": kind, "category": cat, "metric": primary,
                             "true_shift": shift, "margin": emargin,
                             "seeds": "all" if sub is None else ",".join(map(str, sub)),
                             "outcome": outcome,
                             "ratio": p["ratio"] if p else float("nan"),
                             "effect": paired["effect"] if paired else float("nan"),
                             "p_mean": paired["p_mean"] if paired else float("nan"),
                             "n_targets": paired["n_targets"] if paired else 0,
                             "ci_width_ratio": paired["ci_width_ratio"] if paired else float("nan"),
                             "p_w1": paired["p_w1"] if paired else float("nan"),
                             "paired_verdict": paired["paired_verdict"] if paired else "NO DATA",
                             "top1_effect": paired["top1_effect"] if paired else float("nan"),
                             "top1_verdict": paired["top1_verdict"] if paired else "NO DATA",
                             **{f"flag_{k}": v for k, v in flags.items()}})
            print(f"[sensitivity] {cand_name} / {cat}: shift {shift:+.4f}", flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(out_dir / "sensitivity_detail.csv", index=False)
    full = df[df["seeds"] == "all"]
    subs = df[df["seeds"] != "all"]
    rate = subs.groupby(["candidate", "kind", "category", "metric", "true_shift", "margin"], dropna=False)[
        [f"flag_{k}" for k, _ in METHODS]].mean().reset_index()
    rate.to_csv(out_dir / "sensitivity.csv", index=False)

    # Summary: detection on known-bad changes (by size of the true shift) and false alarms.
    lines = ["# Sensitivity of the comparison statistics", "",
             f"Baseline: {args.baseline}. Harmless changes: {', '.join(harmless)}. "
             f"Known-bad changes: {', '.join(damaged)}.", "",
             "Each statistic is computed per category on all 5 seeds and on every subset of "
             f"{args.subset_size} seeds ({len(subsets) - 1} subsets). 'Shift' is the paired change "
             "(candidate - baseline) of the primary metric on all seeds, measured on the same data, so this "
             "describes how the statistics behave on these runs, not an independent power estimate. Losses "
             "are grouped by size relative to the category's margin; gains are listed separately (they "
             "should not fail). A candidate with no scorable results in a category counts as the largest "
             "loss. Bins with very few cases are marked; do not read rates from them.", ""]
    df_k = rate.copy()
    df_k["size"] = (-df_k["true_shift"] / df_k["margin"]).fillna(float("inf"))   # loss size; < 0 = gain
    bad = df_k["kind"] == "known-bad"
    bins = [("harmless changes (false alarms)", df_k["kind"] == "harmless"),
            ("known-bad, gain (should pass)", bad & (df_k["size"] < 0)),
            ("known-bad, loss < 0.5 x margin", bad & (df_k["size"] >= 0) & (df_k["size"] < 0.5)),
            ("known-bad, loss 0.5-1 x margin", bad & (df_k["size"] >= 0.5) & (df_k["size"] < 1)),
            ("known-bad, loss 1-2 x margin", bad & (df_k["size"] >= 1) & (df_k["size"] < 2)),
            ("known-bad, loss >= 2 x margin", bad & (df_k["size"] >= 2))]
    lines += ["Fraction of (candidate, category) cases flagged, averaged over seed subsets:", "",
              "| Cases | n | " + " | ".join(lbl for _, lbl in METHODS) + " |",
              "|---|---|" + "---|" * len(METHODS)]
    for label, mask in bins:
        sub = df_k[mask]
        if sub.empty:
            continue
        lines.append(f"| {label}{' (too few cases)' if len(sub) < 5 else ''} | {len(sub)} | " +
                     " | ".join(f"{sub[f'flag_{k}'].mean():.0%}" for k, _ in METHODS) + " |")
    lines += ["", "Per candidate and category (all seeds; flagged by which statistic):", "",
              "| Candidate | Category | Targets | Shift | Margin | W1 ratio | p (W1) | Mean change | Mean verdict | Top-1 change | Top-1 verdict | Width ratio | Outcome |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in full.iterrows():
        lines.append(f"| {r['candidate']} | {r['category']} | {r['n_targets']} | {r['true_shift']:+.4f} | {r['margin']:g} | "
                     f"{r['ratio']:.2f} | {r['p_w1']:.3g} | {r['effect']:+.4f} | {r['paired_verdict']} | "
                     f"{r['top1_effect']:+.4f} | {r['top1_verdict']} | {r['ci_width_ratio']:.2f} | {r['outcome']} |")
    ratios = full["ci_width_ratio"].replace([float("inf")], float("nan")).dropna()
    if len(ratios):
        lines += ["", f"Top-1 vs mean interval width (same rule, same bootstrap): median ratio {ratios.median():.2f} "
                      f"over {len(ratios)} candidate x category comparisons (> 1 means the mean over samples gives a "
                      "narrower interval, i.e. detects smaller changes with the same data)."]
    (out_dir / "sensitivity.md").write_text("\n".join(lines))
    print("\n".join(lines[:20 + len(bins)]))

    # Plot: detection rate vs |true shift| / margin, one panel per statistic.
    try:
        # Inline: matplotlib and seaborn are optional (see plots.py).
        from accuracy_ab import plots
        plots.sensitivity_plot(out_dir, df_k, METHODS, args.subset_size)
    except Exception as e:
        print(f"[plots] WARNING: sensitivity plot failed: {e}")
    print(f"[sensitivity] wrote {out_dir}/sensitivity.md, sensitivity.csv, sensitivity_detail.csv")
    return 0

