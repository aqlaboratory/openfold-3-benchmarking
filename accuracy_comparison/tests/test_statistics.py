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
Tests for the statistics in accuracy_ab (stats.py, analyze.py), on synthetic scores.

Run with either:
    pytest tests/
    python3 tests/test_statistics.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from accuracy_ab import analyze, categories, report, stats  # noqa: E402
from accuracy_ab import run as of3run  # noqa: E402

CATEGORY = "interface_protein_protein"   # primary metric: dockq, margin 0.05
CAT = categories.load_categories()[CATEGORY]
METRIC = "dockq"
THRESHOLD = 0.5
SUCCESS_MARGIN = 0.05
SEEDS = range(5)
SAMPLES = range(1, 6)
NB = 2000                                # bootstrap size in tests (speed)
PASSING = analyze.PASSING_OUTCOMES


def make_table(unit_means: dict, spread: float = 0.02, shift=0.0, spread_scale: float = 1.0,
               seed_noise: float = 0.03) -> pd.DataFrame:
    """
    One row per unit x seed x sample. Scores = unit mean + a per-seed offset (shared
    by baseline and candidate, like a shared random seed) + symmetric per-sample
    offsets, so the mean per seed is exactly unit mean + seed offset + shift.
    `shift` may be a number or {unit: shift}.
    """
    rng = np.random.default_rng(0)
    offsets = np.array([-2, -1, 0, 1, 2]) * spread * spread_scale
    rows = []
    for unit, mean in unit_means.items():
        seed_offsets = rng.normal(0, seed_noise, len(SEEDS))
        sh = shift.get(unit, 0.0) if isinstance(shift, dict) else shift
        for seed in SEEDS:
            for i, sample in enumerate(SAMPLES):
                value = mean + seed_offsets[seed] + offsets[i] + sh
                rows.append({"category": CATEGORY, "unit": unit, "target": unit.split(":")[0],
                             "seed": seed, "sample": sample, METRIC: value,
                             "rank_score": 1.0 - 0.1 * i})
    return pd.DataFrame(rows)


# 12 targets, means away from the DockQ success cutoffs (0.23, 0.49).
UNITS = {f"{i}T{i:02d}:AB": 0.60 + 0.02 * i for i in range(12)}


def outcome(cand, base, rel=None):
    rows, _, missing = stats.compare(cand, base, [METRIC], THRESHOLD)
    succ = stats.success_rates(cand, base, CAT, SUCCESS_MARGIN, n_boot=NB)
    paired = (stats.paired_tests(cand, base, METRIC, CAT.equivalence_margin, n_perm=500, n_boot=NB)
              if cand is not None and len(cand) else None)
    return analyze.category_outcome(rows, METRIC, missing, succ, paired, rel), rows, succ, paired


# --- decision rule -------------------------------------------------------------

def test_endpoint_decision_rule():
    d = stats.endpoint_decision
    assert d(-0.10, -0.15, -0.06, 0.05) == "WORSE"          # whole interval beyond -margin
    assert d(-0.06, -0.09, -0.01, 0.05) == "WORSE"          # estimate beyond -margin, interval excludes 0
    assert d(-0.06, -0.12, +0.01, 0.05) == "INCONCLUSIVE"   # estimate beyond, but could be 0
    assert d(-0.02, -0.06, +0.02, 0.05) == "INCONCLUSIVE"   # lower bound beyond -margin
    assert d(-0.02, -0.04, -0.01, 0.05) == "PASS"           # non-inferior (a real but small loss)
    assert d(+0.03, -0.01, +0.09, 0.05) == "PASS"           # one-sided: an uncertain gain still passes
    assert d(+0.08, +0.02, +0.14, 0.05) == "IMPROVED"
    assert d(-0.06, -0.08, -0.05, 0.05) == "WORSE"
    assert d(-0.05, -0.08, -0.01, 0.05) == "INCONCLUSIVE"         # estimate exactly at the margin
    assert d(-0.06, -0.10, 0.0, 0.05) == "INCONCLUSIVE"           # interval touches 0
    assert d(-0.01, -0.05, +0.02, 0.05) == "PASS"                 # lower bound exactly at -margin
    assert d(+0.06, -0.01, +0.12, 0.05) == "PASS"
    assert d(float("nan"), float("nan"), float("nan"), 0.05) == "INCONCLUSIVE"


# --- outcomes ------------------------------------------------------------------

def test_identical_is_no_detectable_change():
    base = make_table(UNITS)
    (verdict, reason), rows, succ, paired = outcome(base.copy(), base)
    assert verdict == "NO DETECTABLE CHANGE"
    assert rows[0]["ratio"] == 0 and paired["identical"]
    assert "identical" in reason
    assert all(x["verdict"] == "PASS" for x in succ)


def test_identical_on_two_targets_is_not_a_pass():
    """The 'interval [0, 0] on 2 systems passes' failure: too few targets can never pass."""
    units = {"1AAA:AB": 0.6, "1BBB:AB": 0.7}
    base = make_table(units)
    (verdict, reason), _, _, paired = outcome(base.copy(), base)
    assert paired["effect_lo"] == 0 and paired["effect_hi"] == 0
    assert verdict == "INCONCLUSIVE" and "screen only" in reason
    assert analyze.overall_outcome([verdict]) == "INCONCLUSIVE"


def test_both_arms_scoring_zero_is_not_a_pass():
    units = {"1AAA:AB": 0.0, "1BBB:AB": 0.0}
    base = make_table(units, spread=0.0, seed_noise=0.0)
    (verdict, _), _, _, _ = outcome(base.copy(), base)
    assert verdict not in PASSING


def test_nothing_to_compare_is_inconclusive():
    verdict, _ = analyze.category_outcome([], METRIC, [], [], None)
    assert verdict == "INCONCLUSIVE"
    assert analyze.overall_outcome([]) == "INCONCLUSIVE"


def test_large_drop_is_worse():
    base = make_table(UNITS)
    (verdict, reason), _, _, paired = outcome(make_table(UNITS, shift=-0.20), base)
    assert verdict == "WORSE"
    assert abs(paired["effect"] + 0.20) < 1e-9
    assert paired["paired_verdict"] == "WORSE" and "beyond -0.05" in reason


def test_large_gain_is_improved_not_worse():
    base = make_table(UNITS)
    (verdict, _), _, _, _ = outcome(make_table(UNITS, shift=+0.20), base)
    assert verdict == "IMPROVED"
    assert analyze.overall_outcome([verdict]) == "PASS"


def test_uncertain_gain_is_not_inconclusive():
    """One-sided: half the targets gain a lot, half nothing; only losses can fail."""
    base = make_table(UNITS)
    shifts = {u: (0.10 if k % 2 else 0.0) for k, u in enumerate(UNITS)}
    (verdict, _), _, _, paired = outcome(make_table(UNITS, shift=shifts), base)
    assert paired["paired_verdict"] in ("PASS", "IMPROVED")
    assert verdict in PASSING


def test_small_real_loss_passes_but_is_flagged():
    base = make_table(UNITS)
    (verdict, reason), _, _, paired = outcome(make_table(UNITS, shift=-0.01), base)
    assert paired["paired_verdict"] == "PASS" and paired["significant_loss"]
    assert verdict in PASSING and analyze.SIGNIFICANT_LOSS_NOTE in reason


def test_shape_change_with_same_mean_is_changed_within_margin():
    """Wider distribution, identical mean per seed: only the distribution check flags it."""
    units = {f"{i}T{i:02d}:AB": 0.80 for i in range(12)}      # wide spread stays above the success cutoffs
    base = make_table(units, seed_noise=0.0)
    (verdict, reason), rows, _, paired = outcome(make_table(units, seed_noise=0.0, spread_scale=4.0), base)
    assert rows[0]["ratio"] > THRESHOLD
    assert abs(paired["effect"]) < 1e-9 and paired["paired_verdict"] == "PASS"
    assert verdict == "CHANGED, WITHIN MARGIN" and "distribution changed" in reason


def test_targets_disagreeing_is_inconclusive():
    """Half the targets lose 0.09, half gain 0.01: estimate -0.04 inside the margin, interval not."""
    units = {f"{i}T{i:02d}:AB": 0.80 for i in range(12)}
    base = make_table(units)
    shifts = {u: (-0.09 if k % 2 else 0.01) for k, u in enumerate(units)}
    (verdict, _), _, _, paired = outcome(make_table(units, shift=shifts), base)
    assert abs(paired["effect"] + 0.04) < 1e-9
    assert paired["paired_verdict"] == "INCONCLUSIVE" and verdict == "INCONCLUSIVE"


def test_interfaces_of_one_target_are_not_independent():
    """10 interfaces of one target all drop; with clustering that is one target's evidence, not ten."""
    units = {f"9BIG:A{chr(66 + k)}": 0.8 for k in range(10)}
    units.update({f"{i}T{i:02d}:AB": 0.8 for i in range(11)})
    base = make_table(units)
    shifts = {u: -0.3 for u in units if u.startswith("9BIG")}
    cand = make_table(units, shift=shifts)
    paired = stats.paired_tests(cand, base, METRIC, 0.05, n_perm=200, n_boot=NB)
    assert paired["n_targets"] == 12 and paired["n_units"] == 21
    # The same data with every interface relabelled as its own target gives a narrower interval.
    relabel = lambda df: df.assign(unit=df["unit"].str.replace("9BIG:", "9BIG", regex=False))
    naive = stats.paired_tests(relabel(cand), relabel(base), METRIC, 0.05, n_perm=200, n_boot=NB)
    assert naive["n_targets"] == 21
    assert (paired["effect_hi"] - paired["effect_lo"]) > (naive["effect_hi"] - naive["effect_lo"])


def test_missing_unit_is_worse():
    base = make_table(UNITS)
    cand = base[base["unit"] != list(UNITS)[-1]].copy()
    (verdict, reason), _, _, _ = outcome(cand, base)
    assert verdict == "WORSE" and list(UNITS)[-1] in reason


def test_lost_structures_are_worse():
    """Three targets lose 15 of 25 scored structures each; the rest are identical."""
    base = make_table(UNITS)
    hit = list(UNITS)[:3]
    cand = base[~(base["unit"].isin(hit) & (base["seed"] >= 2))].copy()
    (verdict, reason), _, succ, _ = outcome(cand, base)
    scored = next(x for x in succ if x["rule"] == "structures scored")
    assert abs(scored["cand_rate"] - (1 - 3 * (15 / 25) / 12)) < 1e-9
    assert scored["verdict"] == "WORSE"                           # 15% of structures lost > 2% limit
    assert verdict == "WORSE" and "structures scored" in reason and "15/25" in reason


def test_three_target_structure_loss_is_worse():
    """The steps_20 ligand case: 3 targets, 11/25 and 3/25 structures not scored -> WORSE, not screen-only."""
    units = {"5SNG:C": 0.6, "7EKA:B": 0.7, "7FTI:C": 0.8}
    base = make_table(units)
    drop = ((base["unit"] == "5SNG:C") & (base["seed"] * 5 + base["sample"] <= 11)) | \
           ((base["unit"] == "7FTI:C") & (base["seed"] * 5 + base["sample"] <= 3))
    (verdict, reason), _, _, _ = outcome(base[~drop].copy(), base)
    assert verdict == "WORSE" and "11/25" in reason


def test_rare_scoring_loss_passes_but_is_named():
    base = make_table(UNITS)
    first = list(UNITS)[0]
    cand = base[~((base["unit"] == first) & (base["seed"] == 0) & (base["sample"] == 1))].copy()
    (verdict, reason), _, _, _ = outcome(cand, base)
    assert verdict in PASSING and f"{first} 1/25 lost" in reason


def test_lost_structures_everywhere_are_worse():
    base = make_table(UNITS)
    cand = base[base["seed"] < 3].copy()                          # every target loses 10 of 25
    (verdict, reason), _, succ, _ = outcome(cand, base)
    assert next(x for x in succ if x["rule"] == "structures scored")["verdict"] == "WORSE"
    assert verdict == "WORSE"


def test_lost_structures_count_as_unsuccessful():
    base = make_table(UNITS, seed_noise=0.0)                      # every structure succeeds (DockQ >= 0.23)
    cand = base[base["seed"] < 3].copy()                          # 15 of 25 remain per target, all successful
    succ = stats.success_rates(cand, base, CAT, SUCCESS_MARGIN, n_boot=NB)
    rule = next(x for x in succ if x["rule"].startswith("DockQ >= 0.23"))
    assert rule["base_rate"] == 1.0 and abs(rule["cand_rate"] - 15 / 25) < 1e-9
    assert rule["verdict"] == "WORSE"


def test_success_rate_drop_without_mean_change_is_worse():
    """Scores straddle the DockQ 0.23 cutoff; a shift inside the mean margin moves many below it."""
    units = {f"{i}T{i:02d}:AB": 0.245 for i in range(12)}
    base = make_table(units, spread=0.005, seed_noise=0.0)
    cand = make_table(units, spread=0.005, seed_noise=0.0, shift=-0.02)
    (verdict, reason), _, succ, paired = outcome(cand, base)
    assert paired["paired_verdict"] == "PASS"
    rule = next(x for x in succ if x["rule"].startswith("DockQ >= 0.23"))
    assert rule["verdict"] == "WORSE" and rule["hi"] < 0
    assert verdict == "WORSE" and "DockQ >= 0.23" in reason


def test_no_candidate_results_is_worse():
    base = make_table(UNITS)
    missing = sorted(set(base["unit"]))
    succ = stats.success_rates(None, base, CAT, SUCCESS_MARGIN, n_boot=NB)
    verdict, _ = analyze.category_outcome([], METRIC, missing, succ, None)
    assert verdict == "WORSE"
    assert next(x for x in succ if x["rule"] == "structures scored")["cand_rate"] == 0.0


# --- top-ranked sample ---------------------------------------------------------

def test_top_ranked_sample_uses_same_rule():
    """Only the top-ranked sample changes; top-1 sees the full drop, judged by the same rule."""
    base = make_table(UNITS)
    cand = base.copy()
    cand.loc[cand["sample"] == 1, METRIC] -= 0.25
    paired = stats.paired_tests(cand, base, METRIC, 0.05, n_perm=200, n_boot=NB)
    assert abs(paired["top1_effect"] + 0.25) < 1e-9 and paired["top1_verdict"] == "WORSE"
    assert abs(paired["effect"] + 0.05) < 1e-9


def test_unscored_top_sample_is_not_replaced_by_the_next_one():
    base = make_table(UNITS)
    cand = base.copy()
    cand.loc[cand["sample"] == 1, METRIC] = np.nan                # top-ranked sample unscored everywhere
    paired = stats.paired_tests(cand, base, METRIC, 0.05, n_perm=200, n_boot=NB)
    # Counted as a failure (score 0), not replaced by the next-ranked sample's score.
    assert paired["top1_verdict"] == "WORSE"
    assert paired["top1_effect"] < -0.5 and paired["top1_unscored_cand"] == 12 * 5


def test_pure_noise_passes():
    rng = np.random.default_rng(1)
    base = make_table(UNITS)
    cand = base.copy()
    cand[METRIC] += rng.normal(0, 0.01, len(cand))
    paired = stats.paired_tests(cand, base, METRIC, 0.05, n_perm=500, n_boot=NB)
    assert paired["paired_verdict"] == "PASS"


def test_sign_flip_p_value_is_calibrated_under_the_null():
    """Over many null draws, about 5% of p-values fall below 0.05 (not far more)."""
    base = make_table(UNITS)
    hits = 0
    for k in range(60):
        rng = np.random.default_rng(100 + k)
        cand = base.copy()
        noise = {u: rng.normal(0, 0.01) for u in UNITS}           # one random shift per target
        cand[METRIC] += cand["unit"].map(noise)
        hits += stats.paired_tests(cand, base, METRIC, 0.05, n_perm=400, n_boot=200, seed=k)["p_mean"] < 0.05
    assert hits / 60 <= 0.15


def test_overall_outcome():
    assert analyze.overall_outcome(["NO DETECTABLE CHANGE", "CHANGED, WITHIN MARGIN", "IMPROVED"]) == "PASS"
    assert analyze.overall_outcome(["NO DETECTABLE CHANGE", "INCONCLUSIVE"]) == "INCONCLUSIVE"
    assert analyze.overall_outcome(["INCONCLUSIVE", "INCOMPLETE"]) == "INCOMPLETE"
    assert analyze.overall_outcome(["INCOMPLETE", "WORSE"]) == "FAIL"


# --- prediction failures (reliability) -------------------------------------------

def predicted_set(df):
    return {(t, int(sd), int(sm)) for t, sd, sm in zip(df["target"], df["seed"], df["sample"])}


def aligned_outcome(cand, base, cand_pred, base_pred):
    b, c, rel = analyze.align_predicted(base, cand, {CATEGORY: base_pred}, {CATEGORY: cand_pred}, CATEGORY)
    (verdict, reason), _, _, _ = outcome(c, b, rel)
    return (verdict, reason), rel


def test_rare_unpredicted_target_passes_but_is_reported():
    """1 of 60 targets not predicted by the candidate (1.7% < 2%): judged on the rest, and listed."""
    units = {f"{i}T{i:02d}:AB": 0.6 + 0.004 * i for i in range(60)}
    base = make_table(units)
    lost = list(units)[0]
    cand = base[base["unit"] != lost].copy()
    (verdict, reason), rel = aligned_outcome(cand, base, predicted_set(cand), predicted_set(base))
    assert verdict in PASSING and "did not predict 1 target" in reason
    assert "1.7%" in reason and lost.split(":")[0] in reason
    assert rel["lost_targets"] == [lost.split(":")[0]]


def test_unpredicted_fraction_boundary():
    """Exactly 2% of the baseline's structures not predicted passes; more is INCOMPLETE."""
    units = {f"{i}T{i:02d}:AB": 0.6 + 0.004 * i for i in range(50)}
    base = make_table(units)
    names = list(units)
    one = base[base["unit"] != names[0]].copy()                   # 25 / 1250 = 2.0%
    two = base[~base["unit"].isin(names[:2])].copy()              # 4.0%
    (v1, _), _ = aligned_outcome(one, base, predicted_set(one), predicted_set(base))
    (v2, _), _ = aligned_outcome(two, base, predicted_set(two), predicted_set(base))
    assert v1 in PASSING and v2 == "INCOMPLETE"


def test_many_unpredicted_targets_is_incomplete():
    base = make_table(UNITS)
    cand = base[base["unit"] != list(UNITS)[-1]].copy()           # 1 of 12 targets = 8% of structures
    (verdict, reason), _ = aligned_outcome(cand, base, predicted_set(cand), predicted_set(base))
    assert verdict == "INCOMPLETE" and "8.3%" in reason
    assert analyze.overall_outcome([verdict, "NO DETECTABLE CHANGE"]) == "INCOMPLETE"


def test_predicted_but_unscored_still_counts_as_worse():
    """Both configs predicted every structure, but the scorer could not score many of the candidate's."""
    base = make_table(UNITS)
    hit = list(UNITS)[:3]
    cand = base[~(base["unit"].isin(hit) & (base["seed"] >= 2))].copy()
    (verdict, reason), rel = aligned_outcome(cand, base, predicted_set(base), predicted_set(base))
    assert rel["lost"] == 0
    assert verdict == "WORSE" and "structures scored" in reason


def test_baseline_failures_are_excluded_too():
    """The baseline failed on a target the candidate predicted: not compared, not held against anyone."""
    base_full = make_table(UNITS)
    extra = list(UNITS)[-1]
    base = base_full[base_full["unit"] != extra].copy()
    worse = make_table(UNITS, shift=-0.20)
    cand = pd.concat([base, worse[worse["unit"] == extra]], ignore_index=True)
    (verdict, _), rel = aligned_outcome(cand, base, predicted_set(cand), predicted_set(base))
    assert rel["gained_targets"] == [extra.split(":")[0]] and rel["lost"] == 0
    assert verdict in PASSING


# --- inputs and logs -----------------------------------------------------------

def test_calibration_must_cover_every_category():
    try:
        categories.check_calibration({"monomer_protein": {}}, "cal.yml", {"monomer_protein": 1, CATEGORY: 1})
    except SystemExit as e:
        assert CATEGORY in str(e)
    else:
        raise AssertionError("missing category was accepted")
    categories.check_calibration({}, None, {CATEGORY: 1})                # no file: defaults allowed


def test_failure_reasons_are_read_from_logs():
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "job.s0.123.out"
        log.write_text("=== predict monomer_protein (3 targets) ===\n"
                       "--- monomer_protein: attempt 1 ---\nstuff\n"
                       "--- monomer_protein: 8ABC alone ---\nline 39: 123 Segmentation fault (core dumped) run_openfold\n"
                       "--- monomer_protein: 8DEF alone ---\nTraceback (most recent call last):\n"
                       "ValueError: Expected a 2D-ndarray for input bonds\n"
                       "--- monomer_protein: 8GHI alone ---\ntorch.OutOfMemoryError: HIP out of memory\n"
                       "=== predict monomer_rna (1 targets) ===\n")
        r = of3run.failure_reasons(Path(d))
    assert r[("monomer_protein", "8ABC")] == "segfault"
    assert r[("monomer_protein", "8DEF")].startswith("error: ValueError")
    assert r[("monomer_protein", "8GHI")] == "out of memory"


def test_failure_reasons_oom_kill_sharded_and_per_category():
    with tempfile.TemporaryDirectory() as d:
        shard = Path(d) / "shards" / "s0"
        shard.mkdir(parents=True)
        (shard / "job.local.out").write_text(
            "--- monomer_protein: 8XYZ alone ---\nslurmstepd: error: Detected 1 oom_kill event\n"
            "--- interface_protein_protein: 8XYZ alone ---\nline 12: 99 Segmentation fault\n"
            "--- monomer_rna: 7ABC alone ---\n/bin/sh: line 1: 42 Killed run_openfold\n")
        r = of3run.failure_reasons(Path(d))
    assert r[("monomer_protein", "8XYZ")] == "out of memory"
    assert r[("interface_protein_protein", "8XYZ")] == "segfault"
    assert r[("monomer_rna", "7ABC")] == "out of memory"


def test_small_sample_interval_is_widened():
    """3 targets with changes -0.1, 0, +0.1: a raw percentile bound cannot pass -0.1; the t-scaled one does."""
    ep = stats.clustered_endpoint({"1A:AB": [-0.1], "2B:AB": [0.0], "3C:AB": [0.1]}, 0.05, n_boot=NB)
    assert ep["lo"] < -0.1 and ep["hi"] > 0.1
    one = stats.clustered_endpoint({"1A:AB": [-0.1, -0.2]}, 0.05, n_boot=NB)
    assert one["verdict"] == "INCONCLUSIVE"                       # a single target gives no interval


def test_heterogeneous_drops():
    worse = {f"{i}T:AB": [-0.08 + 0.02 * ((i % 3) - 1)] for i in range(15)}
    noisy = {f"{i}T:AB": [-0.03 + 0.06 * ((i % 3) - 1)] for i in range(15)}
    assert stats.clustered_endpoint(worse, 0.05, n_boot=NB)["verdict"] == "WORSE"
    assert stats.clustered_endpoint(noisy, 0.05, n_boot=NB)["verdict"] == "INCONCLUSIVE"


def test_success_rate_significant_loss_within_margin_is_flagged():
    """Every target loses exactly 1 of 25 successes (4% < 5%): passes, but is flagged."""
    units = {f"{i}T{i:02d}:AB": 0.80 for i in range(12)}
    base = make_table(units, spread=0.0, seed_noise=0.0)
    cand = base.copy()
    cand.loc[(cand["seed"] == 0) & (cand["sample"] == 1), METRIC] = 0.1
    (verdict, reason), _, succ, _ = outcome(cand, base)
    rule = next(x for x in succ if x["rule"].startswith("DockQ >= 0.23"))
    assert rule["verdict"] == "PASS" and rule["significant_loss"]
    assert verdict in PASSING and "DockQ >= 0.23 (acceptable): significant loss within margin" in reason


def test_success_rate_interval_clusters_interfaces():
    units = {f"9BIG:A{chr(66 + k)}": 0.8 for k in range(10)}
    units.update({f"{i}T{i:02d}:AB": 0.8 for i in range(11)})
    base = make_table(units)
    cand = make_table(units, shift={u: -0.7 for u in units if u.startswith("9BIG")})
    rule = next(x for x in stats.success_rates(cand, base, CAT, SUCCESS_MARGIN, n_boot=NB)
                if x["rule"].startswith("DockQ >= 0.23"))
    assert rule["n_targets"] == 12


def test_partially_unscored_top1_is_not_a_pass():
    base = make_table(UNITS)
    cand = base.copy()
    hit = list(UNITS)[:4]
    cand.loc[cand["unit"].isin(hit) & (cand["sample"] == 1), METRIC] = np.nan
    paired = stats.paired_tests(cand, base, METRIC, 0.05, n_perm=200, n_boot=NB)
    assert paired["top1_verdict"] not in ("PASS", "IMPROVED")
    assert paired["top1_unscored_cand"] == 4 * 5 and paired["top1_unscored_base"] == 0


def test_disjoint_seeds_are_not_a_pass():
    base = make_table(UNITS)
    cand = base.assign(seed=base["seed"] + 5)
    (verdict, _), _, _, paired = outcome(cand, base)
    assert paired is None and verdict not in PASSING


def test_unpaired_reference_comparison_is_informational():
    base = make_table(UNITS)
    rows, _, missing = stats.compare(make_table(UNITS, shift=-0.2), base, [METRIC], THRESHOLD)
    succ = [{"rule": "DockQ >= 0.23 (acceptable)", "base_rate": 0.9, "cand_rate": 0.5, "diff": -0.4,
             "lo": -0.5, "hi": -0.3, "margin": 0.05, "verdict": "WORSE", "n_targets": 12}]
    verdict, reason = analyze.category_outcome(rows, METRIC, missing, succ, None)
    assert verdict == "WORSE" and reason.startswith("unpaired") and "DockQ >= 0.23" in reason


def test_report_renders_edge_cases():
    base = make_table(UNITS)
    cand = make_table(UNITS, shift=-0.01)
    rows, units, missing = stats.compare(cand, base, [METRIC], THRESHOLD)
    succ = stats.success_rates(cand, base, CAT, SUCCESS_MARGIN, n_boot=200)
    paired = stats.paired_tests(cand, base, METRIC, 0.05, n_perm=100, n_boot=200)
    rel = {"lost": 25, "gained": 0, "lost_targets": ["0T00"], "gained_targets": [], "lost_fraction": 0.01,
           "base_structures": 2500, "cand_structures": 2475, "lost_detail": "0T00 25",
           "coverage": {"bundle": 13, "base_predicted": 12, "cand_predicted": 11, "both_predicted": 11},
           "reasons": {"candidate": {(CATEGORY, "0T00"): "segfault"}, "baseline": {}}}
    comps = [{"candidate": "cand", "baseline": "base", "gating": True, "results": {
        CATEGORY: analyze.category_result(rows, units, METRIC, missing, succ, THRESHOLD, paired, rel),
        "monomer_protein": analyze.category_result([], [], "lddt_score", [], [], THRESHOLD, None, None),
    }}]
    with tempfile.TemporaryDirectory() as d:
        report.report(Path(d), comps, THRESHOLD)
        text = (Path(d) / "report.md").read_text()
        rel_csv = (Path(d) / "reliability.csv").read_text()
    assert "**Overall: INCONCLUSIVE**" in text and "0T00 (segfault)" in text
    assert "{" not in rel_csv and "0T00:segfault" in rel_csv


def test_candidate_with_no_rows_keeps_columns():
    """Empty candidate table (e.g. no ligand scored at all): alignment keeps the columns, outcome is WORSE."""
    base = make_table(UNITS)
    empty = base.iloc[0:0].copy()
    b, c, rel = analyze.align_predicted(base, empty, {CATEGORY: predicted_set(base)}, {CATEGORY: predicted_set(base)}, CATEGORY)
    assert list(c.columns) == list(base.columns) and len(c) == 0
    assert c[c["seed"].isin([0, 1])].empty


def test_intervals_stay_within_possible_range():
    ep = stats.clustered_endpoint({"1A:AB": [-0.9], "2B:AB": [0.0], "3C:AB": [0.9]}, 0.05, n_boot=NB)
    assert -1.0 <= ep["lo"] <= ep["hi"] <= 1.0


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
