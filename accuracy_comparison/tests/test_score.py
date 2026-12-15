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
Tests for scoring (manifest handling, scorer commands, reading scorer outputs) and the
OpenFold3 adapter. OpenStructure is not run: the scorer commands go through an EnvHook
that records them.

Run with either:
    pytest tests/
    python3 tests/test_score.py
"""

import json
import shlex
import sys
import tempfile
from operator import itemgetter
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from accuracy_ab import score  # noqa: E402
from accuracy_ab.adapters.of3 import of3_manifest  # noqa: E402
from accuracy_ab.categories import load_categories  # noqa: E402
from accuracy_ab.envhook import EnvHook  # noqa: E402
from accuracy_ab.schemas import PREDICT, SCORE, PredictionRecord  # noqa: E402

CATS = load_categories()
PP, PL, NA = "interface_protein_protein", "interface_protein_ligand", "interface_protein_rna"


def record(tmp: Path, category: str, target: str, sample: int = 1, interfaces: str = "",
           ranking: float | None = 0.9) -> PredictionRecord:
    model, ref = tmp / "in" / f"{target}_{sample}.cif", tmp / "in" / f"{target}_ref.cif"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text("")
    ref.write_text("")
    return PredictionRecord(category, target, 0, sample, str(model), str(ref), interfaces, ranking_score=ranking)


def test_safe_ids_parse_as_the_scoring_scripts_expect():
    for target in ("8C70__1__1.A__1.B", "7SXP", "a_b", "A_B"):
        s = score.safe_id(target)
        stem = f"{s}_seed_3_sample_4_model"
        assert itemgetter(-4, -2)(stem.split("_")) == ("3", "4")   # run_ost.py
        assert stem.split("_")[0] == s == s.lower()                # run_DockQ.py
    assert score.safe_id("a_b") != score.safe_id("A_B")
    assert not score.safe_id("1ABC1").startswith(score.safe_id("1ABC"))   # references are globbed by prefix


def recording_hook(log: Path, help_text: str = "--lddt-pli-amc") -> EnvHook:
    """Records each command it is given (one line each) and prints help_text."""
    script = f'echo "$@" >> {shlex.quote(str(log))}; echo {shlex.quote(help_text)}'
    return EnvHook(("/bin/sh", "-c", script, "sh"))


def test_run_scorers_links_structures_and_runs_each_scorer_through_the_hook():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        records = [record(tmp, PP, "8Q70__x"), record(tmp, PL, "7ABC"), record(tmp, NA, "8PE3"),
                   PredictionRecord(PP, "9XYZ", 0, 1, "", "", failure="segfault")]
        log = tmp / "commands.txt"
        settings = score.ScoreSettings(bench_repo=Path(__file__).resolve().parents[2], ost=recording_hook(log),
                                       dockq=recording_hook(log), workers=3)
        score.run_scorers(records, CATS, tmp / "work", settings, tag="s1")
        commands = log.read_text().splitlines()
        assert any(c.startswith("python3 ") and "run_ost.py" in c and "pred_s1" in c for c in commands)
        assert any("run_DockQ.py" in c and "--num_workers 3" in c for c in commands)
        assert "ost compare-ligand-structures --help" in commands
        layout = score._Layout(tmp / "work", CATS[PP])
        link = layout.model_link(records[0], "s1")
        assert link.is_symlink() and link.resolve() == Path(records[0].model_path).resolve()
        assert layout.ref_link(records[0]).resolve() == Path(records[0].reference_path).resolve()
        assert not (layout.pred_dir("s1") / score.safe_id("9XYZ")).exists()
        runner = (tmp / "work" / PL / "run_ost_s1.yml").read_text()
        assert "amc_flag: --lddt-pli-amc" in runner and "mode: protein_ligand" in runner


def test_materialize_refuses_to_relink_a_structure_elsewhere():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        r = record(tmp, PP, "8Q70")
        layout = score._Layout(tmp / "work", CATS[PP])
        score.materialize([r], layout, "main")
        score.materialize([r], layout, "main")                     # same target: fine
        other = tmp / "other.cif"
        other.write_text("")
        with pytest.raises(FileExistsError):
            score.materialize([PredictionRecord(PP, "8Q70", 0, 1, str(other), r.reference_path)], layout, "main")
        with pytest.raises(FileNotFoundError):
            score.materialize([PredictionRecord(PP, "8Q71", 0, 1, str(tmp / "gone.cif"), r.reference_path)],
                              layout, "main")


def write_output(tmp: Path, r: PredictionRecord, data: dict) -> None:
    out = score._Layout(tmp / "work", CATS[r.category]).output(r)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data))


OST_PP_OUT = {"status": "SUCCESS", "lddt": 0.9, "tm_score": 0.8, "ilddt": 0.7, "rmsd": 1.5,
              "dockq_interfaces": [["A", "A-2", "B", "A"], ["A", "C", "A", "C"]],
              "dockq": [0.6, 0.2], "irmsd": [1.0, 3.0], "lrmsd": [2.0, 9.0]}


def test_collate_reads_scorer_outputs_into_the_score_table():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        pp = record(tmp, PP, "8Q70", interfaces="A,A-2", ranking=0.5)    # only A:A-2 listed
        pp_fail = record(tmp, PP, "8Q70", sample=2)
        pp_missing = record(tmp, PP, "8Q70", sample=3)
        pl = record(tmp, PL, "7ABC")
        na = record(tmp, NA, "8PE3", ranking=None)
        unpredicted = PredictionRecord(NA, "8PE3", 0, 2, "", "", failure="out of memory")
        write_output(tmp, pp, OST_PP_OUT)
        write_output(tmp, pp_fail, {"status": "FAILURE"})
        lig = {"reference_ligand": "F.1.", "model_ligand": "G.1."}
        write_output(tmp, pl, {"status": "SUCCESS", "lddt_pli": {"assigned_scores": [{**lig, "score": 0.8}]},
                               "rmsd": {"assigned_scores": [{**lig, "score": 1.2}]}})
        write_output(tmp, na, {"best_result": {"AB": {"DockQ": 0.7, "F1": 0.6, "iRMSD": 1.1, "LRMSD": 2.2}}})
        t = score.collate([pp, pp_fail, pp_missing, pl, na, unpredicted], CATS, tmp / "work")
    ok = t[t["failure_stage"] == ""].set_index(["unit", "sample", "metric"])["value"]
    assert ok[("8Q70:A|A-2", 1, "dockq")] == 0.6 and ok[("8Q70:A|A-2", 1, "lddt_score")] == 0.9
    assert ok[("8Q70:A|A-2", 1, "ranking_score")] == 0.5
    assert not any(u == "8Q70:AC" for u, _, _ in ok.index)                 # not listed
    assert ok[("7ABC:F", 1, "lddt_pli")] == 0.8 and ok[("7ABC:F", 1, "rmsd")] == 1.2
    assert ok[("8PE3:A|B", 1, "dockq")] == 0.7 and ("8PE3:A|B", 1, "ranking_score") not in ok.index
    failures = {(r.target, r.sample): (r.failure_stage, r.failure_reason)
                for r in t[t["failure_stage"] != ""].itertuples()}
    assert failures == {("8Q70", 2): (SCORE, "OpenStructure status FAILURE"),
                        ("8Q70", 3): (SCORE, "no scorer output (see logs)"),
                        ("8PE3", 2): (PREDICT, "out of memory")}


def test_collate_checks_ligand_assignments_and_unreadable_outputs():
    def ligands(*entries):
        scores = [{"reference_ligand": ref, "model_ligand": mdl, "score": 0.5} for ref, mdl in entries]
        return {"status": "SUCCESS", "lddt_pli": {"assigned_scores": scores}, "rmsd": {"assigned_scores": scores}}

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        unmapped, twice, broken = (record(tmp, PL, t) for t in ("1AAA", "2BBB", "3CCC"))
        write_output(tmp, unmapped, ligands(("F.1.", None)))
        t = score.collate([unmapped], CATS, tmp / "work")
        assert t["failure_reason"].tolist() == ["rmsd-lddt chain mapping"]
        write_output(tmp, twice, ligands(("F.1.", "G.1."), ("F.1.", "H.1.")))
        with pytest.raises(ValueError, match="assigned twice"):
            score.collate([twice], CATS, tmp / "work")
        out = score._Layout(tmp / "work", CATS[PL]).output(broken)
        out.write_text('{"status": "SUCC')
        with pytest.raises(ValueError, match="unreadable scorer output"):
            score.collate([broken], CATS, tmp / "work")


def test_scoring_directory_must_not_look_like_boltz_output():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        settings = score.ScoreSettings(Path("/bench"), EnvHook(), EnvHook(), 1)
        with pytest.raises(ValueError, match="boltz"):
            score.run_scorers([record(tmp, PP, "8Q70")], CATS, tmp / "boltz-vs-of3", settings)


def test_from_collated_without_any_mapped_interface_records_failures():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        pd.DataFrame({"pdbid": ["8V3Q"], "seed_number": [0], "sample_number": [1], "ref_interface": [None],
                      "dockq": [None], "lddt_score": [0.8]}).to_csv(tmp / "pp.csv", index=False)
        r = record(tmp, PP, "8V3Q", interfaces="A,B")
        t = score.from_collated(tmp / "pp.csv", CATS[PP], [r])
    assert t[["failure_stage", "failure_reason"]].values.tolist() == [[SCORE, "not in collated results"]]


def test_monomer_categories_have_one_unit_per_structure():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        r = record(tmp, "monomer_dna", "8D79")
        write_output(tmp, r, OST_PP_OUT)                                    # double strand: has interfaces
        t = score.collate([r], CATS, tmp / "work")
    assert set(t["unit"]) == {"8D79"}
    assert set(t["metric"]) == {"lddt_score", "tm_score", "rmsd", "ilddt", "ranking_score"}


def test_from_collated_rejects_structures_missing_from_the_manifest():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        pd.DataFrame({"pdbid": ["7WR2", "7WR2"], "seed_number": [0, 0], "sample_number": [1, 2],
                      "lddt_score": [0.9, 0.8], "tm_score": [0.9, 0.8], "aggregate_score": [0.5, 0.4]}
                     ).to_csv(tmp / "monomer_protein.csv", index=False)
        r1 = record(tmp, "monomer_protein", "7WR2", sample=1)
        t = score.from_collated(tmp / "monomer_protein.csv", CATS["monomer_protein"], None)
        assert set(t["metric"]) == {"lddt_score", "tm_score", "ranking_score"}
        with pytest.raises(ValueError, match="not predicted in the manifest"):
            score.from_collated(tmp / "monomer_protein.csv", CATS["monomer_protein"], [r1])


def write_of3_sample(root: Path, category: str, target: str, seed: int, sample: int) -> None:
    d = root / category / target / f"seed_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{target}_seed_{seed}_sample_{sample}_model.cif").write_text("")
    (d / f"{target}_seed_{seed}_sample_{sample}_confidences_aggregated.json").write_text(
        json.dumps({"sample_ranking_score": 0.1 * sample, "ptm": 0.5, "iptm": 0.4}))


def test_of3_adapter_lists_predictions_and_expected_failures():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for sample in (1, 2):
            write_of3_sample(root, PP, "8q70", 0, sample)
        (root / PP / "logs").mkdir()                                       # OF3's own log folder
        records = of3_manifest(root, lambda t: Path(f"/refs/{t}.cif"), {(PP, "8Q70"): "A,B"},
                               expected=[(PP, "8q70"), (PP, "9XYZ")], seeds=[0], samples=2,
                               failure_reasons={(PP, "9XYZ"): "segfault"})
    by_key = {(r.target, r.sample): r for r in records}
    assert set(by_key) == {("8q70", 1), ("8q70", 2), ("9XYZ", 1), ("9XYZ", 2)}
    assert by_key[("8q70", 2)].ranking_score == pytest.approx(0.2) and by_key[("8q70", 1)].interfaces == "A,B"
    assert by_key[("8q70", 1)].reference_path == "/refs/8q70.cif"
    assert by_key[("9XYZ", 1)].failure == "segfault" and not by_key[("9XYZ", 1)].predicted


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
