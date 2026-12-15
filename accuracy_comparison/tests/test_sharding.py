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
Tests for splitting targets across jobs (--shards) and per-category sampling.

Run with either:
    pytest tests/
    python3 tests/test_sharding.py
"""

import json
import os
import random
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from accuracy_ab import run as acc  # noqa: E402
from accuracy_ab.analyze import Arm, CategoryTable, restrict_to_common_targets  # noqa: E402
from accuracy_ab.bundle import bundle_interfaces  # noqa: E402
from accuracy_ab.categories import DEFAULT_CATEGORY_FILE, load_categories  # noqa: E402
from accuracy_ab.schemas import PredictionRecord  # noqa: E402
from accuracy_ab.score import from_collated, split_chain_pair, unit_name  # noqa: E402


def fake_resolved(tmp: Path, sizes: dict[str, int], seed: int = 1) -> dict:
    rng = random.Random(seed)
    resolved = {"queries": {}}
    for cat, n in sizes.items():
        qs = {f"{cat}_{i}": {"chains": [{"chain_ids": ["A"] * rng.randint(1, 3),
                                         "sequence": "A" * rng.randint(50, 1500)}]} for i in range(n)}
        p = tmp / f"query_{cat}.json"
        p.write_text(json.dumps({"queries": qs}))
        resolved["queries"][cat] = p
    return resolved


def test_shards_cover_every_target_once_and_are_balanced():
    with tempfile.TemporaryDirectory() as d:
        resolved = fake_resolved(Path(d), {"monomer_protein": 334, "interface_protein_protein": 235,
                                           "monomer_rna": 15})
        shards = acc.shard_assignment(resolved, 8)
        assert shards == acc.shard_assignment(resolved, 8)            # deterministic
        pairs = [(c, n) for sh in shards for c, ns in sh.items() for n in ns]
        assert len(pairs) == 584 and len(set(pairs)) == 584           # each target exactly once
        queries = {c: json.loads(p.read_text())["queries"] for c, p in resolved["queries"].items()}
        loads = [sum(acc.query_size(queries[c][n]) for c, ns in sh.items() for n in ns) for sh in shards]
        assert len(shards) == 8
        assert (max(loads) - min(loads)) / max(loads) < 0.02           # within 2% of each other


def test_more_shards_than_targets_drops_empty_shards():
    with tempfile.TemporaryDirectory() as d:
        resolved = fake_resolved(Path(d), {"monomer_rna": 3})
        shards = acc.shard_assignment(resolved, 8)
        assert len(shards) == 3


def test_query_size_counts_chain_copies():
    q = {"chains": [{"chain_ids": ["A", "B"], "sequence": "A" * 100},
                    {"chain_ids": ["C"], "sequence": None}]}
    assert acc.query_size(q) == 2 * 100 + 30


def make_bundle(tmp: Path, sizes: dict[str, int]) -> Path:
    bundle = tmp / "bundle"
    bundle.mkdir()
    queries, lines = {}, ["group,query"]
    for cat, n in sizes.items():
        for i in range(n):
            name = f"{cat[:4].upper()}{i:03d}"
            queries[name] = {"chains": [{"chain_ids": ["A"], "sequence": "A" * 100}]}
            lines.append(f"{cat},{name}")
    (bundle / "query.json").write_text(json.dumps({"queries": queries}))
    (bundle / "selection.csv").write_text("\n".join(lines) + "\n")
    (bundle / "runner.yaml").write_text("experiment_settings: {}\n")
    return bundle


def test_per_category_sampling_is_reproducible_and_capped():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        bundle = make_bundle(tmp, {"monomer_protein": 50, "monomer_rna": 5})
        r1 = acc.resolve_bundle(bundle, "all", [0, 1], tmp / "out1", per_category=20, sample_seed=0)
        r2 = acc.resolve_bundle(bundle, "all", [0, 1], tmp / "out2", per_category=20, sample_seed=0)
        r3 = acc.resolve_bundle(bundle, "all", [0, 1], tmp / "out3", per_category=20, sample_seed=1)

        def names(r, cat):
            return sorted(json.loads(Path(r["queries"][cat]).read_text())["queries"])

        assert len(names(r1, "monomer_protein")) == 20
        assert len(names(r1, "monomer_rna")) == 5                       # fewer than N: keep all
        assert names(r1, "monomer_protein") == names(r2, "monomer_protein")
        assert names(r1, "monomer_protein") != names(r3, "monomer_protein")
        targets = (tmp / "out1" / "inputs" / "targets.csv").read_text().splitlines()
        assert targets[0] == "category,query" and len(targets) == 26


def write_sample(pred: Path, name: str, seed: int, sample: int, agg: str = "{}") -> None:
    seed_dir = pred / name / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    prefix = seed_dir / f"{name}_seed_{seed}_sample_{sample}"
    Path(f"{prefix}_model.cif").write_text("x")
    Path(f"{prefix}_confidences_aggregated.json").write_text(agg)


def test_pending_resumes_per_target_and_seed():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        q = {"seeds": [0, 1], "queries": {n: {"chains": []} for n in ["AAA", "BBB", "CCC", "DDD"]}}
        (tmp / "q.json").write_text(json.dumps(q))
        pred, stage = tmp / "pred", tmp / "staging"
        for sample in (1, 2):                                    # AAA seed 0 finished earlier
            write_sample(pred, "AAA", 0, sample)
        write_sample(stage, "BBB", 0, 1)                         # BBB seed 0 finished in staging
        write_sample(stage, "BBB", 0, 2)
        write_sample(stage, "DDD", 0, 1)                         # DDD seed 0 killed while writing sample 2
        write_sample(stage, "DDD", 0, 2, agg='{"avg_pl')

        class A:  # minimal argparse stand-in
            query_json, pred_dir, samples, seed, staging = str(tmp / "q.json"), str(pred), 2, 0, str(stage)
            out, list, only = str(tmp / "o.json"), False, None
        assert acc.pending(A) == 0
        assert (pred / "BBB" / "seed_0").is_dir() and not (stage / "BBB" / "seed_0").exists()   # promoted
        assert not (pred / "DDD").exists()                                                         # not complete
        written = json.loads((tmp / "o.json").read_text())
        assert written["seeds"] == [0] and sorted(written["queries"]) == ["CCC", "DDD"]
        A.seed = 1                                               # seed 1 not started for any target
        assert acc.pending(A) == 0
        assert sorted(json.loads((tmp / "o.json").read_text())["queries"]) == ["AAA", "BBB", "CCC", "DDD"]
        A.seed, A.only = 0, "AAA"                                # finished: nothing to do
        assert acc.pending(A) == 3


def test_results_from_other_settings_are_refused():
    import argparse
    with tempfile.TemporaryDirectory() as d:
        config_dir = Path(d)
        args = argparse.Namespace(bundle=Path("/bundle"), seeds="0,1", samples=5, checkpoint="/ckpt.pt")
        cfg = {"name": "cand", "env": {"X": "1"}}
        acc.check_run_settings(config_dir, acc.run_settings(cfg, args))   # nothing there yet
        (config_dir / acc.RUN_SETTINGS).write_text(yaml.safe_dump(acc.run_settings(cfg, args)))
        acc.check_run_settings(config_dir, acc.run_settings(cfg, args))   # same settings
        for changed_cfg, changed_args in [({"name": "cand", "env": {"X": "2"}}, {}),
                                          ({"name": "cand", "env": {"X": "1"}}, {"samples": 1})]:
            try:
                acc.check_run_settings(config_dir, acc.run_settings(
                    changed_cfg, argparse.Namespace(**{**vars(args), **changed_args})))
                raise AssertionError("results from other settings must be refused")
            except SystemExit as e:
                assert "different" in str(e)


def test_job_script_is_valid_bash():
    import argparse
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        resolved = fake_resolved(tmp, {"monomer_protein": 6, "interface_protein_protein": 4})
        resolved["runner"] = {"experiment_settings": {}}
        args = argparse.Namespace(seed_list=[0, 1], samples=2, checkpoint="/ckpt.pt", of3_env="of3",
                                  shards=2, reuse_existing=False, bundle="/bundle", bench_repo="/bench",
                                  conda_sh="/conda.sh", ost_env="ost", workers=4, account=None, partition=None,
                                  gres="gpu:1", time="01:00:00", sbatch_extra=[], module=None,
                                  categories=DEFAULT_CATEGORY_FILE, ost_hook=None, dockq_hook=None)
        jobs = acc.write_config_jobs({"name": "cand"}, resolved, args, tmp / "configs" / "cand")
        assert len(jobs) == 2
        for seed in (0, 1):                                      # one runner per seed; seeds are the outer loop
            runner = yaml.safe_load((tmp / "configs" / "cand" / f"runner.seed_{seed}.yaml").read_text())
            assert runner["experiment_settings"] == {"seeds": [seed], "skip_existing": False}
        text = jobs["cand/s0"].read_text()
        assert text.index("runner.seed_0.yaml") < text.index("=== score seed 0") < text.index("runner.seed_1.yaml")
        for script in jobs.values():
            text = script.read_text()
            assert "ulimit -c 0" in text and " pending " in text
            # The exact marker failure_reasons() parses: '--- <category>: <target> alone ---'
            assert any(f'echo "--- {cat}: $name alone ---"' in text for cat in ("monomer_protein", "interface_protein_protein"))
            assert subprocess.run(["bash", "-n", str(script)]).returncode == 0


def test_provenance_records_the_full_uncommitted_diff():
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        repo = tmp / "of3"
        (repo / "openfold3").mkdir(parents=True)
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git, "init", "-q"], check=True)
        n_files = 25
        for i in range(n_files):
            (repo / "openfold3" / f"m{i}.py").write_text("x = 0\n")
        (repo / "openfold3" / "__init__.py").write_text("")
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
        for i in range(n_files):
            (repo / "openfold3" / f"m{i}.py").write_text("x = 1\n")
        (repo / "openfold3" / "new.py").write_text("")

        out = subprocess.run(["bash", "-c", acc.package_provenance("openfold3", tmp)], check=True,
                             capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(repo)}).stdout
        assert out.count("OF3_DIRTY  M ") == n_files and "OF3_DIRTY ?? openfold3/new.py" in out
        assert (tmp / "provenance.diff").read_text().count("+x = 1") == n_files


def test_failed_fetch_stops_a_branch_checkout():
    import argparse
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        repo = tmp / "of3"
        repo.mkdir()
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
        (repo / "f").write_text("x")
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
        subprocess.run([*git, "remote", "add", "origin", str(tmp / "unreachable")], check=True)
        commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        args = argparse.Namespace(of3_repo=str(repo), out_dir=tmp / "out")

        cfg = {"name": "branch", "git_ref": "main"}
        try:
            acc.prepare_checkout(cfg, args)
            raise AssertionError("a failed fetch must stop a checkout of a branch")
        except SystemExit as e:
            assert "fetch" in str(e)
        cfg = {"name": "sha", "git_ref": commit[:12]}            # present locally: no fetch needed
        acc.prepare_checkout(cfg, args)
        assert cfg["resolved_commit"] == commit


def test_matmul_noise_config_sets_env_and_pythonpath():
    import argparse
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        resolved = fake_resolved(tmp, {"monomer_protein": 2})
        resolved["runner"] = {"experiment_settings": {}}
        args = argparse.Namespace(seed_list=[0], samples=1, checkpoint="/ckpt.pt", of3_env="of3",
                                  shards=1, reuse_existing=False, bundle="/bundle", bench_repo="/bench",
                                  conda_sh="/conda.sh", ost_env="ost", workers=4, account=None, partition=None,
                                  gres="gpu:1", time="01:00:00", sbatch_extra=[], module=None,
                                  categories=DEFAULT_CATEGORY_FILE, ost_hook=None, dockq_hook=None)
        cfg = {"name": "noise", "matmul_noise": {"ulp": 10, "seed": 3}}
        text = next(iter(acc.write_config_jobs(cfg, resolved, args, tmp / "configs" / "noise").values())).read_text()
        recorded = yaml.safe_load((tmp / "configs" / "noise" / "config.yaml").read_text())
        assert recorded["env"]["OF3_MATMUL_NOISE_ULP"] == "10" and recorded["env"]["OF3_MATMUL_NOISE_SEED"] == "3"
        assert "export OF3_MATMUL_NOISE_ULP=10" in text
        assert f"export PYTHONPATH={acc.MATMUL_NOISE_DIR}" in text
        try:
            acc.write_config_jobs({"name": "bad", "matmul_noise": {"eps": 1}}, resolved, args, tmp / "bad")
        except SystemExit:
            pass
        else:
            raise AssertionError("matmul_noise without ulp accepted")


def test_extra_checkouts_go_on_pythonpath_and_into_provenance():
    import argparse
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        repo = tmp / "kernels"
        repo.mkdir()
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git, "init", "-q"], check=True)
        (repo / "kern").mkdir()
        (repo / "kern" / "__init__.py").write_text("")
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
        commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

        cfg = {"name": "cand", "pythonpath": "/of3", "env": {"MY_VAR": "1"},
               "extra_checkouts": [{"package": "kern", "repo": str(repo), "git_ref": commit},
                                   {"package": "other", "path": "/other"}]}
        resolved = fake_resolved(tmp, {"monomer_rna": 2})
        resolved["runner"] = {"experiment_settings": {}}
        args = argparse.Namespace(seed_list=[0], samples=1, checkpoint="/ckpt.pt", of3_env="of3",
                                  shards=1, reuse_existing=False, bundle="/bundle", bench_repo="/bench",
                                  conda_sh="/conda.sh", ost_env="ost", workers=4, account=None, partition=None,
                                  gres="gpu:1", time="01:00:00", sbatch_extra=[], module=None,
                                  of3_repo=None, out_dir=tmp / "out", categories=DEFAULT_CATEGORY_FILE,
                                  ost_hook=None, dockq_hook=None)
        acc.prepare_checkout(cfg, args)
        kern_path = cfg["extra_checkouts"][0]["path"]
        assert (Path(kern_path) / "kern" / "__init__.py").exists()
        assert cfg["extra_checkouts"][0]["resolved_commit"] == commit

        script = acc.write_config_jobs(cfg, resolved, args, tmp / "configs" / "cand")["cand"]
        text = script.read_text()
        exports = [line for line in text.splitlines() if line.startswith("export PYTHONPATH=")]
        # Each export prepends, so the final order is /of3, the kern checkout, /other.
        assert [e.split("=", 1)[1].split("$")[0] for e in exports] == ["/other", kern_path, "/of3"]
        provenance = text.split("Record exactly")[1].split("provenance.txt ")[0]
        assert all(s in provenance for s in ("OF3_COMMIT", "kern_IMPORTED_FROM", "other_IMPORTED_FROM", "MY_VAR",
                                             "provenance.kern.diff"))
        assert subprocess.run(["bash", "-n", str(script)]).returncode == 0

        bad = {"name": "bad", "extra_checkouts": [{"package": "kern", "path": "/p", "git_ref": "x"}]}
        try:
            acc.prepare_checkout(bad, args)
            raise AssertionError("path together with git_ref must be rejected")
        except SystemExit:
            pass


def test_listed_interfaces_with_chain_copies_are_kept():
    with tempfile.TemporaryDirectory() as d:
        bundle = Path(d)
        (bundle / "metadata.csv").write_text(
            "query,interface_chain_1,interface_chain_2,chain_id,modality,reference_basename,group\n"
            "8Q70,A,A-2,,protein_protein,8q70-assembly1.cif,interface_protein_protein\n"
            "7WKP,B,A,,protein_protein,7wkp-assembly1.cif,interface_protein_protein\n")
        # collate_ppi writes ref_interface with "-" removed from the chain IDs.
        pd.DataFrame({"pdbid": ["8Q70", "7WKP", "7WKP"], "seed_number": 0, "sample_number": 1,
                      "ref_interface": ["AA2", "BA", "AC"], "dockq": [0.7, 0.8, 0.9]}).to_csv(bundle / "c.csv")
        listed = bundle_interfaces(bundle)
        records = [PredictionRecord("interface_protein_protein", t, 0, 1, f"/{t}.cif", "/ref.cif",
                                    listed[("interface_protein_protein", t)]) for t in ("8Q70", "7WKP")]
        cat = load_categories()["interface_protein_protein"]
        kept = from_collated(bundle / "c.csv", cat, records)
        assert list(kept.loc[kept["metric"] == "dockq", "unit"]) == ["8Q70:A|A-2", "7WKP:A|B"]


def test_chain_pair_labels_of_the_collators_are_split():
    # collate_ppi.py (sorted IDs, "-" removed) and collate_DockQ.py / run_DockQ.py (DockQ's order, "-" kept)
    cases = {"AB": ("A", "B"), "AA2": ("A", "A-2"), "A2B2": ("A-2", "B-2"), "A2B": ("A-2", "B"),
             "BA": ("B", "A"), "AB-2": ("A", "B-2"), "A-2B-2": ("A-2", "B-2"), "B-2A": ("B-2", "A"),
             "A12B": ("A-12", "B")}
    assert {label: split_chain_pair(label) for label in cases} == cases
    cat = load_categories()["interface_protein_protein"]
    assert unit_name(cat, "7WKP", "B-2", "A") == unit_name(cat, "7WKP", "A", "B-2") == "7WKP:A|B-2"
    for label in ("A", "ABC", "AABB", "A2", "2AB", "aB", "A-B", ""):
        try:
            split_chain_pair(label)
        except ValueError:
            continue
        raise AssertionError(f"{label!r} accepted")


def test_collated_rows_without_an_interface_are_dropped():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "collated.csv"
        # collate_ppi.py's row for a structure in which no interface could be mapped
        path.write_text("pdbid,seed_number,sample_number,ref_interface,dockq\n"
                        "8ABC,0,1,AB,0.7\n"
                        "8ABC,0,2,AB,0.8\n"
                        "8DEF,0,1,,\n")
        cat = load_categories()["interface_protein_protein"]
        scores = from_collated(path, cat, None, {"8ABC": {"8ABC:A|B"}, "8DEF": {"8DEF:A|B"}})
    assert sorted(scores.loc[scores["metric"] == "dockq", "unit"]) == ["8ABC:A|B", "8ABC:A|B"]


def test_common_targets_only_keeps_targets_every_config_predicted():
    df = pd.DataFrame({"target": ["AAA", "BBB", "CCC"], "lddt_score": [0.9, 0.8, 0.7]})
    base = Arm("base", {"monomer_protein": CategoryTable(df, "lddt_score", [])},
               {"monomer_protein": {("AAA", 0, 1), ("BBB", 0, 1), ("CCC", 0, 1)}}, {})
    cand = Arm("cand", {"monomer_protein": CategoryTable(df[df["target"] != "CCC"], "lddt_score", [])},
               {"monomer_protein": {("AAA", 0, 1), ("BBB", 0, 1)}}, {})
    (base, cand), counts = restrict_to_common_targets([base, cand])
    assert list(base.tables["monomer_protein"].df["target"]) == ["AAA", "BBB"]
    assert base.predicted["monomer_protein"] == {("AAA", 0, 1), ("BBB", 0, 1)}
    assert counts == {"monomer_protein": 2}


def test_ordered_batches_follow_the_order_round_robin():
    order = ([("A", f"a{i}") for i in range(10)] + [("B", f"b{i}") for i in range(10)]
             + [("A", f"a{i}") for i in range(10, 13)] + [("B", "b10")])
    shards = acc.ordered_batches(order, 3)
    assert [[(c, len(ns)) for c, ns in sh] for sh in shards] == [[("A", 10), ("B", 1)], [("B", 10)], [("A", 3)]]
    assert sorted((c, n) for sh in shards for c, ns in sh for n in ns) == sorted(order)
    assert acc.ordered_batches([("A", f"a{i}") for i in range(12)], 1) == [[("A", [f"a{i}" for i in range(10)]),
                                                                           ("A", ["a10", "a11"])]]


def test_target_order_selects_and_orders_targets():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        bundle = make_bundle(tmp, {"monomer_protein": 5, "interface_protein_rna": 3})
        order = [("interface_protein_rna", "INTE001"), ("monomer_protein", "mono003"), ("monomer_protein", "MONO000")]
        r = acc.resolve_bundle(bundle, "all", [0], tmp / "out", order=order)
        assert r["order"] == [("interface_protein_rna", "INTE001"), ("monomer_protein", "MONO003"),
                              ("monomer_protein", "MONO000")]
        assert sorted(json.loads(Path(r["queries"]["monomer_protein"]).read_text())["queries"]) == \
            ["MONO000", "MONO003"]
        assert (tmp / "out" / "inputs" / "order.csv").read_text().splitlines()[1] == "interface_protein_rna,INTE001"
        for bad in ([("interface_protein_rna", "MONO003")], [("interface_protein_rna", "INTE001")] * 2):
            with pytest.raises(SystemExit):
                acc.resolve_bundle(bundle, "all", [0], tmp / "bad", order=bad)
        with pytest.raises(SystemExit, match="replaces"):
            acc.resolve_bundle(bundle, "INTE001", [0], tmp / "bad", order=order)


def test_config_shards_and_work_order_shape_the_job_scripts():
    import argparse
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        resolved = fake_resolved(tmp, {"monomer_protein": 4, "monomer_rna": 2})
        order = [("monomer_rna", "monomer_rna_1"), ("monomer_protein", "monomer_protein_2"),
                 ("monomer_protein", "monomer_protein_0"), ("monomer_rna", "monomer_rna_0")]
        resolved.update(runner={"experiment_settings": {}}, order=order)
        args = argparse.Namespace(seed_list=[0], samples=2, checkpoint="/ckpt.pt", of3_env="of3",
                                  shards=1, reuse_existing=False, bundle="/bundle", bench_repo="/bench",
                                  conda_sh="/conda.sh", ost_env="ost", workers=4, account=None, partition=None,
                                  gres="gpu:1", time="01:00:00", sbatch_extra=[], module=None,
                                  categories=DEFAULT_CATEGORY_FILE, ost_hook=None, dockq_hook=None)
        jobs = acc.write_config_jobs({"name": "cand", "shards": 2}, resolved, args, tmp / "configs" / "cand")
        assert sorted(jobs) == ["cand/s0", "cand/s1"]
        s0 = jobs["cand/s0"].read_text()
        assert s0.index("query_000_monomer_rna.json") < s0.index("query_001_monomer_rna.json")
        inputs = tmp / "configs" / "cand" / "shards" / "s0" / "inputs"
        assert list(json.loads((inputs / "query_001_monomer_rna.json").read_text())["queries"]) == ["monomer_rna_0"]
        s1 = (tmp / "configs" / "cand" / "shards" / "s1" / "inputs" / "query_000_monomer_protein.json").read_text()
        assert list(json.loads(s1)["queries"]) == ["monomer_protein_2", "monomer_protein_0"]


def test_runner_writes_float32_npz_confidences_unless_a_config_overrides_it():
    import argparse
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        resolved = fake_resolved(tmp, {"monomer_rna": 1})
        resolved["runner"] = {"experiment_settings": {}, "output_writer_settings": {"structure_format": "cif"}}
        args = argparse.Namespace(seed_list=[0], samples=1, checkpoint="/ckpt.pt", of3_env="of3",
                                  shards=1, reuse_existing=False, bundle="/bundle", bench_repo="/bench",
                                  conda_sh="/conda.sh", ost_env="ost", workers=4, account=None, partition=None,
                                  gres="gpu:1", time="01:00:00", sbatch_extra=[], module=None,
                                  categories=DEFAULT_CATEGORY_FILE, ost_hook=None, dockq_hook=None)
        for name, overrides, expected in (
                ("a", {}, "npz"),
                ("b", {"output_writer_settings": {"full_confidence_output_format": "json"}}, "json")):
            acc.write_config_jobs({"name": name, "runner_overrides": overrides}, resolved, args, tmp / name)
            writer = yaml.safe_load((tmp / name / "runner.seed_0.yaml").read_text())["output_writer_settings"]
            assert writer == {"structure_format": "cif", "full_confidence_output_format": expected,
                              "full_confidence_output_dtype": "float32"}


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
