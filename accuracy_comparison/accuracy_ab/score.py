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
Scoring: a prediction manifest in, a long score table out (see schemas.py).

The per-structure scorers are this repository's scripts, unchanged: scripts/run_ost.py
(OpenStructure compare-structures / compare-ligand-structures) and
scripts/foldbench_dockq/run_DockQ.py. They read a directory layout and parse
target, seed and sample from file names, so scoring links each structure into that
layout under a name derived from its target (safe_id), runs the scripts through an
EnvHook, and reads their per-structure JSON outputs back by the paths it chose. The
JSON outputs are read here rather than by the collate_*.py scripts, which need
OpenFold3 confidence files.
"""

import functools
import hashlib
import json
import os
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from accuracy_ab.categories import DOCKQ, OST_PL, OST_PP, Categories, CategoryDef
from accuracy_ab.envhook import EnvHook
from accuracy_ab.schemas import (PREDICT, RANKING_METRIC, SCORE, SCORE_COLUMNS, PredictionRecord, failure_row,
                                 metric_row, validate_score_table)

# Metrics each scorer writes besides the category's own (for reporting and pairplots).
SCORER_METRICS = {
    OST_PP: ["dockq", "ilddt", "lddt_score", "tm_score", "rmsd", "oligo_gdtts", "oligo_gdtha", "irmsd", "lrmsd"],
    OST_PL: ["lddt_pli", "rmsd"],
    DOCKQ: ["dockq", "f1", "iRMSD", "LRMSD"],
}
# OpenStructure compare-structures: whole-structure scores (output key -> metric).
_OST_STRUCTURE_METRICS = {"lddt": "lddt_score", "tm_score": "tm_score", "rmsd": "rmsd",
                          "oligo_gdtts": "oligo_gdtts", "oligo_gdtha": "oligo_gdtha"}
_OST_INTERFACE_METRICS = {"dockq": "dockq", "irmsd": "irmsd", "lrmsd": "lrmsd"}
_DOCKQ_METRICS = {"DockQ": "dockq", "F1": "f1", "iRMSD": "iRMSD", "LRMSD": "LRMSD"}
_SAFE_CHARS = re.compile(r"[^a-z0-9]")


@dataclass(frozen=True)
class ScoreSettings:
    """Where the scoring scripts are and how to run them."""
    bench_repo: Path       # openfold-3-benchmarking checkout (its scripts/)
    ost: EnvHook           # runs commands with `ost` on PATH (run_ost.py, OpenStructure actions)
    dockq: EnvHook         # runs run_DockQ.py (needs biopython, biotite, openfold3)
    workers: int


# A reference chain ID as the collators and DockQ write it: one letter, then for a
# further copy of a chain in the assembly its copy number ("A-2", or "A2" from
# collate_ppi.py, which removes the "-").
_CHAIN_ID = r"([A-Z])(?:-?([0-9]+))?"
_CHAIN_PAIR = re.compile(_CHAIN_ID * 2)


def split_chain_pair(label: str) -> tuple[str, str]:
    """
    The two reference chain IDs of an interface label from collate_ppi.py,
    collate_DockQ.py or run_DockQ.py, which concatenate the IDs without a
    separator (e.g. "AA2" or "AA-2" for A with A-2). This relies on every chain
    ID being one letter with an optional copy number, true of every published
    collated result. Labels that don't split that way are an error. This would
    silently misparse a pair like "AA" with "2" as "A" with "A-2", but no
    collated result has IDs like that.
    """
    m = _CHAIN_PAIR.fullmatch(label)
    if m is None:
        raise ValueError(f"interface label {label!r} is not two chain IDs of the form "
                         "<letter>[<copy number>]")
    letter_1, copy_1, letter_2, copy_2 = m.groups()
    return _chain_id(letter_1, copy_1), _chain_id(letter_2, copy_2)


def _chain_id(letter: str, copy: str | None) -> str:
    """A chain ID with its copy number written as OpenStructure and the bundle metadata do ("A-2")."""
    return f"{letter}-{copy}" if copy else letter


def unit_name(category: CategoryDef, target: str, chain_1: str, chain_2: str) -> str:
    """
    The unit of an interface: "<TARGET>:<ligand chain>" for protein-ligand, else
    "<TARGET>:<chain>|<chain>" with the pair sorted.
    """
    key = chain_2 if category.scorer == OST_PL else "|".join(sorted((chain_1, chain_2)))
    return f"{target}:{key}"


def listed_units(record: PredictionRecord, category: CategoryDef) -> set[str] | None:
    """The interface units the manifest lists for a structure; None means all."""
    pairs = record.interface_pairs()
    if not pairs or not category.interface_units:
        return None
    return {unit_name(category, record.target, c1, c2) for c1, c2 in pairs}


def safe_id(target: str) -> str:
    """
    A file-name stem for a target that the scoring scripts parse correctly: lower
    case (run_DockQ.py globs references in lower case), no "_" (all scripts split
    file names on it), and a hash suffix so distinct targets never share a prefix.
    """
    digest = hashlib.sha1(target.encode()).hexdigest()[:8]
    return f"{_SAFE_CHARS.sub('', target.lower())[:32]}-{digest}"


class _Layout:
    """Files of one category under the scoring work directory."""

    def __init__(self, work_dir: Path, category: CategoryDef):
        self.root = work_dir / category.name
        self.category = category
        self.refs = self.root / "refs"
        self.outputs = self.root / ("dockq" if category.scorer == DOCKQ else "ost")

    def pred_dir(self, tag: str) -> Path:
        return self.root / f"pred_{tag}"

    def log_dir(self, tag: str) -> Path:
        return self.root / "logs" / tag

    def model_link(self, r: PredictionRecord, tag: str) -> Path:
        s = safe_id(r.target)
        return self.pred_dir(tag) / s / f"seed_{r.seed}" / f"{s}_seed_{r.seed}_sample_{r.sample}_model.cif"

    def ref_link(self, r: PredictionRecord) -> Path:
        return self.refs / f"{safe_id(r.target)}.cif"

    def output(self, r: PredictionRecord) -> Path:
        s = safe_id(r.target)
        if self.category.scorer == DOCKQ:
            return self.outputs / f"{s}_seed_{r.seed}_sample_{r.sample}_model_ref_{s}.json"
        return self.outputs / f"{s}_seed_{r.seed}_sample_{r.sample}.json"


def _link(link: Path, target: str) -> None:
    """A symlink to target; an existing link must already point there."""
    target = os.path.abspath(target)
    if os.path.lexists(link):
        if os.readlink(link) != target:
            raise FileExistsError(f"{link} points to {os.readlink(link)}, not {target}")
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target)
    except FileExistsError:   # made concurrently by another shard
        if os.readlink(link) != target:
            raise


def materialize(records: Iterable[PredictionRecord], layout: _Layout, tag: str) -> int:
    """Links predicted structures and their references into the layout; returns how many."""
    n = 0
    for r in records:
        if not r.predicted:
            continue
        for path in (r.model_path, r.reference_path):
            if not Path(path).is_file():
                raise FileNotFoundError(f"{r.category} {r.key}: {path} does not exist")
        _link(layout.model_link(r, tag), r.model_path)
        _link(layout.ref_link(r), r.reference_path)
        n += 1
    return n


@functools.cache
def ost_amc_flag(ost: EnvHook) -> str:
    """LDDT-PLI 'add model contacts' flag of the installed OST (renamed after OST 2.8)."""
    out = subprocess.run(ost.command("ost", "compare-ligand-structures", "--help"),
                         capture_output=True, text=True, check=False)
    if "--lddt-pli-amc" not in out.stdout + out.stderr and "--lddt-pli-add-mdl-contacts" not in out.stdout + out.stderr:
        raise RuntimeError(f"`ost compare-ligand-structures --help` via {ost} printed neither LDDT-PLI "
                           f"model-contacts flag (exit {out.returncode}):\n{(out.stdout + out.stderr)[-2000:]}")
    return "--lddt-pli-add-mdl-contacts" if "--lddt-pli-add-mdl-contacts" in out.stdout + out.stderr \
        else "--lddt-pli-amc"


def ost_runner_settings(category: CategoryDef, workers: int, amc_flag: str | None) -> dict:
    """run_ost.py's runner YAML for a category."""
    mode = "protein_ligand" if category.scorer == OST_PL else "protein_protein"
    settings = {"mode": mode, "n_processes": workers, "chunksize": 1, "ref_ext": "cif", "skip_existing": True,
                # OF3 model files have no SEQRES; OST >= 2.9 needs fault-tolerant mode
                "fault_tolerant": True}
    if mode == "protein_protein":
        # RMSD / GDT-TS / GDT-HA (superposition-based), for reporting and pairplots.
        settings["rigid_scores"] = True
    else:
        settings.update({"lddt_pli": True, "rmsd": True, "use_amc": True, "amc_flag": amc_flag})
    return settings


def scorer_command(layout: _Layout, settings: ScoreSettings, tag: str, runner_yml: Path) -> list[str]:
    """The command that scores every structure linked under layout.pred_dir(tag)."""
    scripts = settings.bench_repo / "scripts"
    if layout.category.scorer == DOCKQ:
        return settings.dockq.command(
            "python3", str(scripts / "foldbench_dockq" / "run_DockQ.py"),
            "--model_cif_dir", str(layout.pred_dir(tag)), "--reference_cif_dir", str(layout.refs),
            "--output_dir", str(layout.outputs), "--num_workers", str(settings.workers), "--skip_existing",
            "--tmp_dir", str(layout.root / f"tmp_{tag}"))
    return settings.ost.command(
        "python3", str(scripts / "run_ost.py"), "--pred-dir", str(layout.pred_dir(tag)),
        "--ref-dir", str(layout.refs), "--output-dir", str(layout.outputs), "--runner-yml", str(runner_yml),
        "--log-dir", str(layout.log_dir(tag)))


def run_scorers(records: list[PredictionRecord], categories: Categories, work_dir: Path,
                settings: ScoreSettings, tag: str = "main") -> None:
    """
    Runs the per-structure scorers on every predicted structure of the manifest. Outputs
    are kept and not recomputed, so this can run repeatedly as predictions land, and
    shards (distinct tags) can share one work_dir.
    """
    # Absolute: the scorers run in another working directory.
    work_dir = work_dir.resolve()
    if "boltz" in str(work_dir):
        # run_ost.py parses seed and sample from Boltz's layout for any path containing "boltz".
        raise ValueError(f"the scoring directory must not contain 'boltz' (run_ost.py reads such paths "
                         f"as Boltz outputs): {work_dir}")
    for cat in sorted({r.category for r in records}):
        category = categories[cat]
        layout = _Layout(work_dir, category)
        if not materialize([r for r in records if r.category == cat], layout, tag):
            continue
        runner_yml = layout.root / f"run_ost_{tag}.yml"
        if category.scorer != DOCKQ:
            amc = ost_amc_flag(settings.ost) if category.scorer == OST_PL else None
            runner_yml.write_text(yaml.safe_dump(ost_runner_settings(category, settings.workers, amc)))
        (layout.root / f"tmp_{tag}").mkdir(parents=True, exist_ok=True)
        cmd = scorer_command(layout, settings, tag, runner_yml)
        print(f"[score] {cat}: {' '.join(cmd)[:400]}", flush=True)
        # cwd: run_DockQ.py imports a sibling module.
        subprocess.run(cmd, cwd=settings.bench_repo / "scripts" / "foldbench_dockq", check=True)


def _structure_rows(r: PredictionRecord, data: dict, has_interfaces: bool) -> list[dict]:
    rows = [metric_row(r.category, r.target, r.target, r.seed, r.sample, metric, data.get(key))
            for key, metric in _OST_STRUCTURE_METRICS.items() if key in data]
    if has_interfaces and "ilddt" in data:
        rows.append(metric_row(r.category, r.target, r.target, r.seed, r.sample, "ilddt", data["ilddt"]))
    return rows


def parse_ost_structures(r: PredictionRecord, category: CategoryDef, data: dict) -> list[dict] | str:
    """
    Rows from an OpenStructure compare-structures output, as collate_ppi.py reads it;
    a failure reason instead if there is nothing to score.
    """
    if data["status"] != "SUCCESS":
        return f"OpenStructure status {data['status']}"
    interfaces = data["dockq_interfaces"]
    structure = _structure_rows(r, data, bool(interfaces))
    if not category.interface_units:
        return structure
    rows = []
    for i, ig in enumerate(interfaces):
        unit = unit_name(category, r.target, ig[0], ig[1])
        for key, metric in _OST_INTERFACE_METRICS.items():
            rows.append(metric_row(r.category, r.target, unit, r.seed, r.sample, metric, data[key][i]))
        rows += [{**x, "unit": unit} for x in structure]
    return rows or "no interface could be mapped to the reference"


def parse_ost_ligands(r: PredictionRecord, category: CategoryDef, data: dict) -> list[dict] | str:
    """Rows from an OpenStructure compare-ligand-structures output, as collate_pli.py reads it."""
    if data["status"] != "SUCCESS":
        return f"OpenStructure status {data['status']}"
    lddt_entries, rmsd_entries = data["lddt_pli"]["assigned_scores"], data["rmsd"]["assigned_scores"]
    for entries in (lddt_entries, rmsd_entries):
        refs = [e["reference_ligand"] for e in entries]
        if len(set(refs)) != len(refs):
            raise ValueError(f"{r.category} {r.key}: a reference ligand is assigned twice: {refs}")
    lddt_pli = {e["reference_ligand"]: e["score"] for e in lddt_entries}
    rmsd = {e["reference_ligand"]: e["score"] for e in rmsd_entries}
    unmapped = any(e.get("model_ligand") is None for e in [*lddt_entries, *rmsd_entries])
    if set(rmsd) - set(lddt_pli) or unmapped:
        return "rmsd-lddt chain mapping"   # collate_pli.py drops these structures
    rows = []
    for ref_ligand, value in rmsd.items():
        unit = f"{r.target}:{ref_ligand.replace('.1.', '')}"
        rows.append(metric_row(r.category, r.target, unit, r.seed, r.sample, "rmsd", value))
        rows.append(metric_row(r.category, r.target, unit, r.seed, r.sample, "lddt_pli", lddt_pli[ref_ligand]))
    return rows or "no ligand could be assigned to the reference"


def parse_dockq(r: PredictionRecord, category: CategoryDef, data: dict) -> list[dict] | str:
    """Rows from a run_DockQ.py output, as collate_DockQ.py reads it."""
    rows = []
    for interface, result in data["best_result"].items():
        unit = unit_name(category, r.target, *split_chain_pair(interface))
        rows += [metric_row(r.category, r.target, unit, r.seed, r.sample, metric, result[key])
                 for key, metric in _DOCKQ_METRICS.items()]
    return rows or "no interface could be mapped to the reference"


_PARSERS = {OST_PP: parse_ost_structures, OST_PL: parse_ost_ligands, DOCKQ: parse_dockq}


def _keep_listed(rows: list[dict], listed: set[str] | None, structure_level: bool) -> list[dict]:
    if listed is None or structure_level:
        return rows
    return [x for x in rows if x["unit"] in listed]


def collate(records: list[PredictionRecord], categories: Categories, work_dir: Path) -> pd.DataFrame:
    """The score table of a manifest from the scorers' outputs under work_dir."""
    rows = []
    for r in records:
        if not r.predicted:
            rows.append(failure_row(r.category, r.target, r.seed, r.sample, PREDICT, r.failure))
            continue
        category = categories[r.category]
        out = _Layout(work_dir, category).output(r)
        if not out.exists():
            rows.append(failure_row(r.category, r.target, r.seed, r.sample, SCORE, "no scorer output (see logs)"))
            continue
        try:
            data = json.loads(out.read_text())
        except json.JSONDecodeError as e:
            raise ValueError(f"unreadable scorer output {out} (e.g. a scorer killed while writing it; "
                             "delete it to score the structure again)") from e
        parsed = _PARSERS[category.scorer](r, category, data)
        if isinstance(parsed, str):
            rows.append(failure_row(r.category, r.target, r.seed, r.sample, SCORE, parsed))
            continue
        kept = _keep_listed(parsed, listed_units(r, category), not category.interface_units)
        if not kept:
            rows.append(failure_row(r.category, r.target, r.seed, r.sample, SCORE, "no listed interface scored"))
            continue
        rows += kept + _ranking_rows(r, {x["unit"] for x in kept})
    return _table(rows, records)


def _ranking_rows(r: PredictionRecord, units: set[str]) -> list[dict]:
    if r.ranking_score is None:
        return []
    return [metric_row(r.category, r.target, u, r.seed, r.sample, RANKING_METRIC, r.ranking_score)
            for u in sorted(units)]


def _table(rows: list[dict], records: list[PredictionRecord]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=SCORE_COLUMNS)
    df = validate_score_table(df, "score table")
    covered = set(zip(df["category"], df["target"], df["seed"], df["sample"]))
    missing = [r for r in records if (r.category, *r.key) not in covered]
    if missing:
        raise RuntimeError(f"{len(missing)} manifest structures have no row in the score table, e.g. {missing[0]}")
    return df


def score(records: list[PredictionRecord], categories: Categories, work_dir: Path,
          settings: ScoreSettings, tag: str = "main") -> pd.DataFrame:
    """Runs the scorers on a manifest and returns its score table."""
    unknown = sorted({r.category for r in records} - set(categories))
    if unknown:
        raise ValueError(f"manifest categories without a definition: {unknown}")
    run_scorers(records, categories, work_dir, settings, tag)
    return collate(records, categories, work_dir)


def from_collated(path: Path, category: CategoryDef, records: list[PredictionRecord] | None,
                  listed: dict[str, set[str]] | None = None) -> pd.DataFrame:
    """
    A score table from a collated CSV of the repository's collate_*.py scripts (earlier
    runs of the tool, or published results). With records (the manifest the CSV was
    scored from), structures in neither are added as failures. listed: interface units
    to keep per target (default: from the records' interfaces).
    """
    d = pd.read_csv(path, dtype={"pdbid": str, "ref_interface": str})
    d = d.rename(columns={"seed_number": "seed", "sample_number": "sample"})
    if d["pdbid"].isna().any():
        raise ValueError(f"{path}: rows without a pdbid (or a target named like a missing value, e.g. 'NA')")
    d["target"] = d["pdbid"]
    if listed is None and records is not None:
        listed = {}
        for r in records:
            units = listed_units(r, category)
            if units is not None:
                listed.setdefault(r.target, set()).update(units)
    # "unit" = what a distribution is computed over: the target for per-structure
    # metrics, the target+interface (or ligand) for interface metrics.
    if "ref_interface" in d.columns and category.interface_units:
        # collate_ppi.py writes a row without an interface for a structure in which no
        # interface could be mapped; it has no interface metrics.
        d = d[d["ref_interface"].notna()]
        refs = d["ref_interface"].astype(str)
        if category.scorer == OST_PL:
            d["unit"] = d["target"] + ":" + refs
        else:
            d["unit"] = [unit_name(category, t, *split_chain_pair(x)) for t, x in zip(d["target"], refs)]
        if listed:
            # A boolean Series: with an empty list pandas would select no columns instead of no rows.
            keep = [u in listed.get(t, {u}) for t, u in zip(d["target"], d["unit"])]
            d = d[pd.Series(keep, index=d.index, dtype=bool)]
    else:
        d["unit"] = d["target"]
        d = d.drop_duplicates(subset=["target", "seed", "sample"])
    metrics = [m for m in dict.fromkeys([*category.metrics, *SCORER_METRICS[category.scorer]]) if m in d.columns]
    rank_col = next((c for c in ("sample_ranking_score", "ranking_score", "aggregate_score") if c in d.columns), None)
    if rank_col:
        d = d.rename(columns={rank_col: RANKING_METRIC})
        metrics.append(RANKING_METRIC)
    long = d.melt(id_vars=["target", "unit", "seed", "sample"], value_vars=metrics, var_name="metric")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long = long.assign(category=category.name, failure_stage="", failure_reason="")[SCORE_COLUMNS]
    if records is None:
        return validate_score_table(long, str(path))
    scored = set(zip(long["target"], long["seed"], long["sample"]))
    stray = scored - {r.key for r in records if r.category == category.name and r.predicted}
    if stray:
        raise ValueError(f"{path}: {len(stray)} scored structures are not predicted in the manifest, "
                         f"e.g. {sorted(stray)[0]}")
    extra = [failure_row(r.category, r.target, r.seed, r.sample, PREDICT, r.failure) if not r.predicted
             else failure_row(r.category, r.target, r.seed, r.sample, SCORE, "not in collated results")
             for r in records if r.category == category.name and r.key not in scored]
    return _table([*long.to_dict("records"), *extra], [r for r in records if r.category == category.name])
