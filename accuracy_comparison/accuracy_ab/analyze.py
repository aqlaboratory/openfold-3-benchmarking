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
Analysis of score tables: per category, compare each candidate arm with the
baseline arm and decide an outcome (see PASSING_OUTCOMES and category_outcome).

Inputs are one score table per arm (schemas.py) and the category definitions
(categories.py); nothing here depends on the model or on a directory layout.
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from accuracy_ab import stats
from accuracy_ab.categories import Categories, CategoryDef
from accuracy_ab.schemas import PREDICT, RANKING_METRIC, read_score_table

# A candidate that could not predict more than this fraction of the structures the
# baseline predicted (in a category) is INCOMPLETE: too much is missing to judge.
MAX_UNPREDICTED_FRACTION = 0.02
# Minimum number of distinct targets compared in a category before it can pass, unless
# the category file sets min_targets. With fewer, a bootstrap interval is unreliable (and
# identical results on two or three targets would otherwise look like a confident pass),
# so the category is INCONCLUSIVE ("screen only") unless it is clearly WORSE.
MIN_TARGETS = 10

StructureKey = tuple[str, int, int]   # (target, seed, sample)
_ID_COLUMNS = ["category", "unit", "target", "seed", "sample"]


class CategoryTable(NamedTuple):
    """One arm's scores in one category: a row per unit, seed and sample, a column per metric."""
    df: pd.DataFrame
    primary: str
    metrics: list[str]


@dataclass
class Arm:
    """One arm's scores, ready for analysis."""
    name: str
    tables: dict[str, CategoryTable]
    # {category: structures predicted}, None when unknown (e.g. published results).
    predicted: dict[str, set[StructureKey]] | None
    # {(category, target): why it could not be predicted}
    failure_reasons: dict[tuple[str, str], str]


class CategoryResult(NamedTuple):
    """One category of one comparison."""
    rows: list[dict]           # distribution check per metric (stats.compare)
    units: list[dict]          # distribution check per unit
    primary: str
    missing: list[str]         # units scored in the baseline only
    succ: list[dict]           # success-rate endpoints
    threshold: float
    paired: dict | None        # paired endpoints (stats.paired_tests)
    reliability: dict | None   # prediction failures and coverage (align_predicted)
    outcome: str
    reason: str


def wide_table(scores: pd.DataFrame, category: CategoryDef) -> CategoryTable | None:
    """One category's metric rows of a score table as a CategoryTable; None if it has none."""
    ok = scores[(scores["category"] == category.name) & (scores["failure_stage"] == "")]
    if ok.empty:
        return None
    w = ok.set_index(["unit", "target", "seed", "sample", "metric"])["value"].unstack("metric").reset_index()
    w.columns.name = None
    w.insert(0, "category", category.name)
    rank = w.pop(RANKING_METRIC) if RANKING_METRIC in w.columns else float("nan")
    metrics = [m for m in category.metrics if m in w.columns]
    others = [c for c in w.columns if c not in _ID_COLUMNS and c not in metrics]
    w = w[[*_ID_COLUMNS, *metrics, *others]].assign(rank_score=rank)
    return CategoryTable(w, category.primary, metrics)


def arm_from_scores(name: str, scores: pd.DataFrame, categories: Categories,
                    predicted_known: bool = True) -> Arm:
    """
    An Arm from a score table. Every structure in the table that has no prediction
    failure counts as predicted (scored or not); with predicted_known=False (a table
    that only lists scored structures) the predicted sets are unknown.
    """
    unknown = sorted(set(scores["category"]) - set(categories))
    if unknown:
        raise ValueError(f"arm {name}: categories not in the category definitions: {unknown}")
    tables = {c: t for c in sorted(set(scores["category"]))
              if (t := wide_table(scores, categories[c])) is not None}
    failed = scores[scores["failure_stage"] == PREDICT]
    reasons = {(r.category, r.target): r.failure_reason for r in failed.itertuples()}
    if not predicted_known:
        return Arm(name, tables, None, reasons)
    done = scores[scores["failure_stage"] != PREDICT]
    predicted: dict[str, set[StructureKey]] = {c: set() for c in set(scores["category"])}
    for r in done[["category", "target", "seed", "sample"]].drop_duplicates().itertuples():
        predicted[r.category].add((r.target, int(r.seed), int(r.sample)))
    return Arm(name, tables, predicted, reasons)


def load_arm(name: str, path: Path, categories: Categories) -> Arm:
    return arm_from_scores(name, read_score_table(path), categories)


def align_predicted(base_df, cand_df, base_pred, cand_pred, category):
    """
    Keep only structures (target, seed, sample) that both configs predicted, so the
    accuracy comparison is not affected by inference failures (crashes, timeouts,
    inputs that fail to featurize). Those are reported separately ("reliability").
    A structure both configs predicted but only the baseline could score still
    counts against the candidate: that reflects the structure, not the run.
    Returns (base_df, cand_df, reliability or None).
    """
    if base_pred is None or cand_pred is None or category not in base_pred:
        return base_df, cand_df, None
    bp, cp = base_pred.get(category, set()), cand_pred.get(category, set())
    common = bp & cp
    lost = Counter(t for t, _, _ in bp - cp)
    gained = Counter(t for t, _, _ in cp - bp)

    def keep(df):
        if df is None:
            return None
        keys = zip(df["target"], df["seed"].astype(int), df["sample"].astype(int))
        # A boolean Series (not a plain list): with an empty list pandas would select
        # columns instead of rows and return a frame with no columns.
        return df[pd.Series([k in common for k in keys], index=df.index, dtype=bool)]

    rel = {"base_structures": len(bp), "cand_structures": len(cp),
           "lost": sum(lost.values()), "gained": sum(gained.values()),
           "lost_fraction": (sum(lost.values()) / len(bp)) if bp else 0.0,
           "lost_targets": sorted(lost), "gained_targets": sorted(gained),
           "lost_detail": ", ".join(f"{t} {n}" for t, n in sorted(lost.items()))}
    return keep(base_df), keep(cand_df), rel


def coverage(n_bundle, base_pred, cand_pred, category) -> dict:
    def targets(pred):
        return {t for t, _, _ in (pred or {}).get(category, set())}
    b, c = targets(base_pred), targets(cand_pred)
    return {"bundle": n_bundle if n_bundle is not None else "-", "base_predicted": len(b),
            "cand_predicted": len(c), "both_predicted": len(b & c)}


# Outcome per category:
#   NO DETECTABLE CHANGE   - accuracy non-inferior and the distribution check finds no
#                            change beyond its threshold (not the same as bitwise identical)
#   CHANGED, WITHIN MARGIN - the predictions changed, but accuracy is non-inferior
#   IMPROVED               - accuracy is higher beyond the margin (passes; worth a look)
#   INCONCLUSIVE           - the data cannot show non-inferiority (interval reaches
#                            beyond the margin, too few targets, or nothing to compare)
#   INCOMPLETE             - the candidate could not predict more than
#                            MAX_UNPREDICTED_FRACTION of the structures the baseline predicted
#   WORSE                  - accuracy or a success rate dropped beyond its margin, or
#                            results are missing
# Accuracy is judged on structures both configs predicted; prediction failures are
# reported separately (reliability) and always listed in the outcome reason.
PASSING_OUTCOMES = ("NO DETECTABLE CHANGE", "CHANGED, WITHIN MARGIN", "IMPROVED")
SIGNIFICANT_LOSS_NOTE = "significant loss within margin"


def category_outcome(rows, primary, missing, succ, paired=None, reliability=None,
                     min_targets: int = MIN_TARGETS) -> tuple[str, str]:
    """(outcome, reason) for one category; see PASSING_OUTCOMES above."""
    outcome, reason = _accuracy_outcome(rows, primary, missing, succ, paired, min_targets)
    rel = reliability or {}
    if rel.get("lost"):
        names = rel["lost_targets"]
        note = (f"candidate did not predict {len(names)} target(s) the baseline predicted "
                f"({rel['lost_fraction']:.1%} of structures): {', '.join(names[:10])}{' ...' if len(names) > 10 else ''}")
        if outcome != "WORSE" and rel["lost_fraction"] > MAX_UNPREDICTED_FRACTION:
            return "INCOMPLETE", f"{note}; accuracy on the rest: {outcome}" + (f" ({reason})" if reason else "")
        reason = f"{reason}; {note}" if reason else note
    return outcome, reason


def _succ_text(x) -> str:
    if x["rule"] == "structures scored":
        return (f"structures scored: net {x['diff']:+.1%} of the baseline's ({x['lost']} lost, {x['gained']} gained; "
                f"limit -{x['margin']:.0%})" + (f" ({x['detail']})" if x.get("detail") else ""))
    return (f"{x['rule']}: {x['base_rate']:.0%} -> {x['cand_rate']:.0%} "
            f"(change {x['diff']:+.0%} [{x['lo']:+.0%}, {x['hi']:+.0%}], margin -{x['margin']:.0%})")


def _accuracy_outcome(rows, primary, missing, succ, paired, min_targets) -> tuple[str, str]:
    p = next((r for r in rows if r["metric"] == primary), None)
    if p is None:
        if missing:
            return "WORSE", "no scorable results in the candidate"
        return "INCONCLUSIVE", "nothing to compare in this category"
    if not paired:
        # Unpaired (e.g. against published results with other seeds): informational.
        worse = ([f"missing in candidate: {', '.join(missing)}"] if missing else []) + \
                [_succ_text(x) for x in succ if x["verdict"] == "WORSE"]
        unsure = [_succ_text(x) for x in succ if x["verdict"] == "INCONCLUSIVE"]
        w1 = "distribution changed" if p["w1_changed"] else "no distribution change detected"
        return ("WORSE" if worse else "INCONCLUSIVE"), "unpaired, informational: " + "; ".join(worse + unsure + [w1])
    worse, unsure = [], []
    if missing:
        worse.append(f"missing in candidate: {', '.join(missing)}")
    for x in succ:
        txt = _succ_text(x)
        if x["verdict"] == "WORSE":
            worse.append(txt)
        elif x["verdict"] == "INCONCLUSIVE":
            unsure.append(txt)
    m = paired["margin"]
    ci = f"{primary} {paired['effect']:+.3f} [{paired['effect_lo']:+.3f}, {paired['effect_hi']:+.3f}]"
    if paired["paired_verdict"] == "WORSE":
        worse.append(f"{ci}, beyond -{m:g}")
    elif paired["paired_verdict"] == "INCONCLUSIVE":
        unsure.append(f"{ci} reaches beyond -{m:g}")
    if worse:
        return "WORSE", "; ".join(worse)
    if unsure:
        return "INCONCLUSIVE", "; ".join(unsure)
    notes = [f"{ci}, margin -{m:g}"]
    if paired.get("significant_loss"):
        notes.append(f"{primary}: {SIGNIFICANT_LOSS_NOTE}")
    for x in succ:
        if x.get("significant_loss"):
            notes.append(_succ_text(x) if x["rule"] == "structures scored"
                         else f"{x['rule']}: {SIGNIFICANT_LOSS_NOTE} ({x['diff']:+.1%})")
    if paired.get("identical"):
        notes.append("scores identical to the baseline")
    if paired["n_targets"] < min_targets:
        return "INCONCLUSIVE", (f"only {paired['n_targets']} target(s) compared (minimum {min_targets}); "
                                f"screen only: " + "; ".join(notes))
    if paired["paired_verdict"] == "IMPROVED":
        return "IMPROVED", "; ".join(notes)
    if p["w1_changed"]:
        notes.insert(1, f"distribution changed (W1 ratio {p['ratio']:.2f} > {p['threshold']:g})")
        return "CHANGED, WITHIN MARGIN", "; ".join(notes)
    return "NO DETECTABLE CHANGE", "; ".join(notes)


def category_verdict(rows, primary, missing, succ, paired=None, reliability=None,
                     min_targets: int = MIN_TARGETS) -> str:
    return category_outcome(rows, primary, missing, succ, paired, reliability, min_targets)[0]


def overall_outcome(outcomes: list[str]) -> str:
    if not outcomes:
        return "INCONCLUSIVE"
    if "WORSE" in outcomes:
        return "FAIL"
    if "INCOMPLETE" in outcomes:
        return "INCOMPLETE"
    if any(o not in PASSING_OUTCOMES for o in outcomes):
        return "INCONCLUSIVE"
    return "PASS"


def restrict_to_common_targets(arms: list[Arm]) -> tuple[list[Arm], dict[str, int]]:
    """
    Keep, per category, only the targets every arm has predicted. Returns the
    restricted arms and per-category target counts to use as the expected counts.
    """
    if any(a.predicted is None for a in arms):
        raise SystemExit("--common-targets-only needs to know every arm's predicted structures.")
    cats = set().union(*(a.predicted.keys() for a in arms))
    common = {cat: set.intersection(*({t for t, _, _ in a.predicted.get(cat, set())} for a in arms))
              for cat in cats}
    out = []
    for a in arms:
        tables = {cat: CategoryTable(df[df["target"].isin(common.get(cat, set()))], primary, metrics)
                  for cat, (df, primary, metrics) in a.tables.items()}
        predicted = {cat: {k for k in a.predicted.get(cat, set()) if k[0] in common[cat]} for cat in cats}
        out.append(Arm(a.name, tables, predicted, a.failure_reasons))
    return out, {cat: len(common[cat]) for cat in cats}


def compare_category(base: Arm, cand: Arm, category: CategoryDef,
                     expected_targets: dict[str, int] | None) -> CategoryResult:
    """The comparison of one category: base against cand, on the structures both predicted."""
    cat, thr = category.name, category.ratio_threshold
    n_expected = (expected_targets or {}).get(cat)
    if cat not in base.tables:
        # Expected (listed, or scored for the candidate) but no baseline results.
        rel = {"lost": 0, "gained": 0, "lost_targets": [], "gained_targets": [], "lost_fraction": 0.0,
               "base_structures": 0, "cand_structures": 0, "lost_detail": "",
               "coverage": coverage(n_expected, base.predicted, cand.predicted, cat)}
        return category_result([], [], category.primary, [], [], thr, None, rel, category.min_targets)
    base_full, primary, metrics = base.tables[cat]
    cand_df = cand.tables[cat].df if cat in cand.tables else None
    base_df, cand_df, rel = align_predicted(base_full, cand_df, base.predicted, cand.predicted, cat)
    if rel is not None:
        rel["coverage"] = coverage(n_expected, base.predicted, cand.predicted, cat)
        rel["reasons"] = {"candidate": cand.failure_reasons, "baseline": base.failure_reasons}
    if cand_df is not None and len(cand_df):
        rows, units, missing = stats.compare(cand_df, base_df, metrics, thr)
        paired = stats.paired_tests(cand_df, base_df, primary, category.equivalence_margin)
    else:
        # The candidate produced no results at all for this category.
        rows, units, paired = [], [], None
        missing = sorted(set(base_df.loc[base_df[primary].notna(), "unit"])) if primary in base_df else []
    succ = stats.success_rates(cand_df, base_df, category, category.success_margin)
    return category_result(rows, units, primary, missing, succ, thr, paired, rel, category.min_targets)


def category_result(rows, units, primary, missing, succ, thr, paired, rel,
                    min_targets: int = MIN_TARGETS) -> CategoryResult:
    """A CategoryResult with its outcome (see category_outcome)."""
    outcome, reason = category_outcome(rows, primary, missing, succ, paired, rel, min_targets)
    return CategoryResult(rows, units, primary, missing, succ, thr, paired, rel, outcome, reason)


def analyze_arms(baseline: Arm, candidates: list[Arm], categories: Categories,
                 expected_targets: dict[str, int] | None = None) -> list[dict]:
    """
    One comparison per candidate against the baseline, every category that either arm
    has structures in (scored or not) or that expected_targets lists ({category:
    number of targets expected}).
    Returns [{"candidate", "baseline", "results": {category: CategoryResult}, "gating"}].
    """
    comparisons = []
    for cand in candidates:
        cats = sorted(set(baseline.tables) | set(cand.tables) | set(baseline.predicted or {})
                      | set(cand.predicted or {}) | {c for c in (expected_targets or {}) if c in categories})
        res = {cat: compare_category(baseline, cand, categories[cat], expected_targets) for cat in cats}
        comparisons.append({"candidate": cand.name, "baseline": baseline.name, "results": res, "gating": True})
    return comparisons


def analyze_reference(arms: list[Arm], reference: Arm, categories: Categories) -> list[dict]:
    """
    Unpaired, informational comparisons of every arm against a reference result set
    (e.g. published results with other seeds); they do not gate the overall outcome.
    """
    def keys(df):
        return set(zip(df["target"], df["seed"], df["sample"]))

    comparisons = []
    for arm in arms:
        res = {}
        for cat, (cand, primary, metrics) in arm.tables.items():
            if cat not in reference.tables:
                continue
            category = categories[cat]
            ref = reference.tables[cat].df
            rows, units, missing = stats.compare(cand, ref, metrics, category.ratio_threshold)
            succ = stats.success_rates(cand, ref, category, category.success_margin) if keys(cand) & keys(ref) else []
            res[cat] = category_result(rows, units, primary, missing, succ, category.ratio_threshold, None, None,
                               category.min_targets)
        comparisons.append({"candidate": arm.name, "baseline": f"{reference.name} (published)",
                            "results": res, "gating": False})
    return comparisons

