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
Tests for the prediction manifest, the score table and the category definition file.

Run with either:
    pytest tests/
    python3 tests/test_schemas.py
"""

import math
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from accuracy_ab import categories as cats  # noqa: E402
from accuracy_ab.schemas import (PREDICT, SCORE_COLUMNS, PredictionRecord, failure_row, metric_row,  # noqa: E402
                                 read_manifest, read_score_table, write_manifest, write_score_table)


def test_manifest_round_trip():
    records = [
        PredictionRecord("interface_protein_protein", "8Q70", 0, 1, "/p/8Q70_1.cif", "/r/8q70.cif",
                         "A,A-2;A,B", ranking_score=0.91, ptm=0.8, iptm=None),
        PredictionRecord("monomer_rna", "NA", 1, 2, "/p/na.cif", "/r/na.cif"),
        PredictionRecord("monomer_rna", "NA", 1, 3, "", "", failure="out of memory"),
    ]
    with tempfile.TemporaryDirectory() as d:
        write_manifest(records, Path(d) / "m.csv")
        back = read_manifest(Path(d) / "m.csv")
    assert back == records
    assert back[0].interface_pairs() == [("A", "A-2"), ("A", "B")]
    assert not back[2].predicted and back[2].key == ("NA", 1, 3)


@pytest.mark.parametrize("record, match", [
    (PredictionRecord("c", "T", 0, 1, "/m.cif", "/r.cif", failure="oom"), "exactly one of"),
    (PredictionRecord("c", "T", 0, 1, "", "/r.cif"), "exactly one of"),
    (PredictionRecord("c", "T", 0, 1, "/m.cif", ""), "no reference_path"),
])
def test_manifest_rejects_inconsistent_records(record, match):
    with tempfile.TemporaryDirectory() as d, pytest.raises(ValueError, match=match):
        write_manifest([record], Path(d) / "m.csv")


def test_manifest_rejects_duplicates_and_wrong_columns():
    r = PredictionRecord("c", "T", 0, 1, "/m.cif", "/r.cif")
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError, match="duplicate"):
            write_manifest([r, r], Path(d) / "m.csv")
        (Path(d) / "bad.csv").write_text("category,target\nc,T\n")
        with pytest.raises(ValueError, match="manifest columns"):
            read_manifest(Path(d) / "bad.csv")


def test_score_table_round_trip_keeps_nan_values_and_na_units():
    rows = [metric_row("monomer_rna", "NA", "NA", 0, 1, "lddt_score", 0.75),
            metric_row("monomer_rna", "NA", "NA", 0, 1, "tm_score", None),
            failure_row("monomer_rna", "NA", 0, 2, PREDICT, "segfault")]
    with tempfile.TemporaryDirectory() as d:
        write_score_table(pd.DataFrame(rows, columns=SCORE_COLUMNS), Path(d) / "s.csv")
        back = read_score_table(Path(d) / "s.csv")
    assert list(back["unit"]) == ["NA", "NA", "NA"]
    by_metric = back.set_index("metric")["value"]
    assert by_metric["lddt_score"] == 0.75 and math.isnan(by_metric["tm_score"])
    assert back.loc[back["failure_stage"] == PREDICT, "failure_reason"].item() == "segfault"


def test_score_table_rejects_bad_rows():
    dup = [metric_row("c", "T", "T", 0, 1, "lddt_score", 0.5)] * 2
    bad_failure = [{**failure_row("c", "T", 0, 1, "score", "x"), "metric": "lddt_score"}]
    with tempfile.TemporaryDirectory() as d:
        for rows, match in ((dup, "duplicate"), (bad_failure, "failure rows")):
            with pytest.raises(ValueError, match=match):
                write_score_table(pd.DataFrame(rows, columns=SCORE_COLUMNS), Path(d) / "s.csv")
    with pytest.raises(ValueError, match="failure stage"):
        failure_row("c", "T", 0, 1, "collate", "x")


def test_score_table_allows_one_outcome_per_structure():
    scored = metric_row("c", "T", "T", 0, 1, "lddt_score", 0.5)
    for rows in ([scored, failure_row("c", "T", 0, 1, PREDICT, "oom")],
                 [failure_row("c", "T", 0, 1, PREDICT, "oom"), failure_row("c", "T", 0, 1, "score", "x")]):
        with tempfile.TemporaryDirectory() as d, pytest.raises(ValueError, match="more than one outcome"):
            write_score_table(pd.DataFrame(rows, columns=SCORE_COLUMNS), Path(d) / "s.csv")


def test_read_manifest_rejects_duplicates():
    r = PredictionRecord("c", "T", 0, 1, "/m.cif", "/r.cif")
    with tempfile.TemporaryDirectory() as d:
        write_manifest([r], Path(d) / "m.csv")
        text = (Path(d) / "m.csv").read_text()
        (Path(d) / "m.csv").write_text(text + text.splitlines()[1] + "\n")
        with pytest.raises(ValueError, match="duplicate"):
            read_manifest(Path(d) / "m.csv")


def test_default_categories_match_the_former_constants():
    c = cats.load_categories()
    assert {n: (x.scorer, x.primary, list(x.extra), x.equivalence_margin) for n, x in c.items()} == {
        "monomer_protein": (cats.OST_PP, "lddt_score", ["tm_score"], 0.02),
        "monomer_dna": (cats.OST_PP, "lddt_score", ["tm_score"], 0.02),
        "monomer_rna": (cats.OST_PP, "lddt_score", ["tm_score"], 0.02),
        "interface_protein_protein": (cats.OST_PP, "dockq", ["lddt_score", "tm_score"], 0.05),
        "interface_protein_peptide": (cats.OST_PP, "dockq", ["lddt_score", "tm_score"], 0.05),
        "interface_antibody_antigen": (cats.OST_PP, "dockq", [], 0.05),
        "interface_protein_ligand": (cats.OST_PL, "lddt_pli", ["rmsd"], 0.05),
        "interface_protein_dna": (cats.DOCKQ, "dockq", [], 0.05),
        "interface_protein_rna": (cats.DOCKQ, "dockq", [], 0.05),
    }
    dockq_rules = [("DockQ >= 0.23 (acceptable)", "dockq", ">=", 0.23), ("DockQ >= 0.49 (medium)", "dockq", ">=", 0.49)]
    rules = {n: [(r.label, r.metric, r.op, r.cutoff) for r in x.success_rules] for n, x in c.items()}
    assert rules["interface_antibody_antigen"] == dockq_rules and rules["monomer_rna"] == []
    assert rules["interface_protein_ligand"] == [("ligand RMSD < 2 A", "rmsd", "<", 2.0)]
    assert all(x.ratio_threshold == 0.25 and x.success_margin == 0.05 and x.min_targets == 10 for x in c.values())
    lig = c["interface_protein_ligand"].success_rules[0]
    assert lig.ok(1.9) and not lig.ok(2.0)


def test_category_file_round_trip_and_overrides():
    c = cats.load_categories()
    with tempfile.TemporaryDirectory() as d:
        cats.write_categories(c, Path(d) / "c.yml")
        assert cats.load_categories(Path(d) / "c.yml") == c
    o = cats.with_overrides(c, ratio_threshold=0.5)
    assert all(x.ratio_threshold == 0.5 and x.success_margin == 0.05 for x in o.values())
    cal = cats.with_calibration(c, {"monomer_rna": {"ratio_threshold": 0.3, "observed_ratio": 0.1}})
    assert cal["monomer_rna"].ratio_threshold == 0.3 and cal["monomer_dna"].ratio_threshold == 0.25
    with pytest.raises(ValueError, match="not defined"):
        cats.with_calibration(c, {"no_such_category": {}})


def test_category_file_rejects_unknown_keys_and_scorers():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "c.yml"
        path.write_text("version: 1\ncategories:\n  x: {scorer: ost_protein_protein, primary: lddt_score, "
                        "equivalence_margin: 0.02, success_margin: 0.05, ratio_threshold: 0.25, min_targets: 10, "
                        "margin: 1}\n")
        with pytest.raises(ValueError, match="unknown keys"):
            cats.load_categories(path)
        path.write_text("version: 1\ndefaults: {ratio_threshold: 0.25, success_margin: 0.05, min_targets: 10}\n"
                        "categories:\n  x: {scorer: tm_align, primary: lddt_score, equivalence_margin: 0.02}\n")
        with pytest.raises(ValueError, match="scorer must be"):
            cats.load_categories(path)
        path.write_text("version: 1\ndefaults: {ratio_threshold: 0.25, success_margin: 0.05, min_targets: 10}\n"
                        "categories:\n  x: {scorer: ost_protein_protein, primary: irmsd, equivalence_margin: 0.5}\n")
        with pytest.raises(ValueError, match="primary metric"):
            cats.load_categories(path)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
