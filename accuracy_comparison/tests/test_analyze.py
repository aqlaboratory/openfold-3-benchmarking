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
Tests for analysis from score tables (analyze.py) and the command line over them, on
small synthetic score tables.

Run with either:
    pytest tests/
    python3 tests/test_analyze.py
"""

import dataclasses
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from accuracy_ab import analyze  # noqa: E402
from accuracy_ab.categories import load_categories  # noqa: E402
from accuracy_ab.schemas import (PREDICT, SCORE, SCORE_COLUMNS, failure_row, metric_row,  # noqa: E402
                                 write_score_table)

CATS = load_categories()
PP, MONO = "interface_protein_protein", "monomer_protein"
TARGETS = [f"T{i:02d}" for i in range(12)]
TOOL = Path(__file__).resolve().parent.parent / "of3_accuracy_comparison.py"


def scores(shift: float = 0.0, drop: tuple = (), unscored: tuple = (), seeds=range(3), samples=range(1, 4)):
    """
    A score table: per target one listed interface (PP) and the monomer score, with
    per-seed offsets shared between arms. drop: targets not predicted; unscored: targets
    predicted but not scored.
    """
    rng = np.random.default_rng(0)
    rows = []
    for i, t in enumerate(TARGETS):
        offsets = rng.normal(0, 0.03, len(seeds))
        for s, off in zip(seeds, offsets):
            for n in samples:
                base = 0.5 + 0.02 * i + off + 0.01 * (n - 2)
                for cat, unit, metric in ((PP, f"{t}:AB", "dockq"), (MONO, t, "lddt_score")):
                    if t in drop:
                        rows.append(failure_row(cat, t, s, n, PREDICT, "segfault"))
                    elif t in unscored:
                        rows.append(failure_row(cat, t, s, n, SCORE, "OpenStructure status FAILURE"))
                    else:
                        rows.append(metric_row(cat, t, unit, s, n, metric, base + shift))
                        rows.append(metric_row(cat, t, unit, s, n, "ranking_score", 1.0 - 0.1 * n))
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def outcomes(base_scores, cand_scores, categories=CATS):
    base = analyze.arm_from_scores("base", base_scores, categories)
    cand = analyze.arm_from_scores("cand", cand_scores, categories)
    comp = analyze.analyze_arms(base, [cand], categories)[0]
    return {cat: r.outcome for cat, r in comp["results"].items()}, comp


def test_wide_table_has_one_row_per_unit_seed_sample():
    arm = analyze.arm_from_scores("a", scores(), CATS)
    df, primary, metrics = arm.tables[PP]
    assert primary == "dockq" and metrics == ["dockq"]
    assert list(df.columns) == ["category", "unit", "target", "seed", "sample", "dockq", "rank_score"]
    assert len(df) == 12 * 3 * 3 and df["rank_score"].notna().all()
    assert arm.predicted[PP] == {(t, s, n) for t in TARGETS for s in range(3) for n in range(1, 4)}


def test_identical_scores_are_no_detectable_change():
    result, comp = outcomes(scores(), scores())
    assert result == {PP: "NO DETECTABLE CHANGE", MONO: "NO DETECTABLE CHANGE"}
    assert comp["results"][PP].paired["identical"]


def test_large_drop_is_worse():
    result, _ = outcomes(scores(), scores(shift=-0.2))
    assert result == {PP: "WORSE", MONO: "WORSE"}


def test_prediction_failures_make_the_candidate_incomplete():
    result, comp = outcomes(scores(), scores(drop=("T03",)))
    assert result[PP] == "INCOMPLETE"
    rel = comp["results"][PP].reliability
    assert rel["lost_targets"] == ["T03"] and rel["reasons"]["candidate"][(PP, "T03")] == "segfault"


def test_unscored_structures_count_against_the_candidate():
    result, comp = outcomes(scores(), scores(unscored=("T03",)))
    assert result[PP] == "WORSE"
    assert comp["results"][PP].reliability["lost"] == 0                 # predicted, so not a reliability loss
    succ = {x["rule"]: x for x in comp["results"][PP].succ}
    assert succ["structures scored"]["lost"] == 9


def test_category_where_nothing_was_scored_is_still_reported():
    everything_failed = scores(unscored=tuple(TARGETS))
    result, comp = outcomes(everything_failed, everything_failed)
    assert result == {PP: "INCONCLUSIVE", MONO: "INCONCLUSIVE"}
    assert comp["results"][PP].reason == "nothing to compare in this category"


def test_category_file_sets_the_minimum_number_of_targets():
    strict = {**CATS, PP: dataclasses.replace(CATS[PP], min_targets=20)}
    result, comp = outcomes(scores(), scores(), strict)
    assert result == {PP: "INCONCLUSIVE", MONO: "NO DETECTABLE CHANGE"}
    assert "minimum 20" in comp["results"][PP].reason


def test_command_line_analyzes_score_tables():
    with tempfile.TemporaryDirectory() as d:
        out, bundle = Path(d) / "run", Path(d) / "bundle"
        bundle.mkdir()
        (bundle / "selection.csv").write_text("benchmark,query\n" + "".join(
            f"{c},{t}\n" for c in (PP, MONO) for t in TARGETS))
        configs = []
        for name, table in (("base", scores()), ("cand", scores(shift=-0.2))):
            (out / "configs" / name).mkdir(parents=True)
            write_score_table(table, out / "configs" / name / "scores.csv")
            configs.append(Path(d) / f"{name}.yml")
            configs[-1].write_text(f"name: {name}\n")
        cmd = [sys.executable, str(TOOL), "run", "--analyze-only", "--no-plots", "--strict", "--bundle", str(bundle),
               "--out-dir", str(out), "--baseline", str(configs[0]), "--candidate", str(configs[1]),
               "--checkpoint", "unused"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        report = (out / "report.md").read_text()
    assert proc.returncode == 1, proc.stderr
    assert "**Overall: FAIL**" in report and "| interface_protein_protein | **WORSE** |" in report


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
