#!/usr/bin/env python3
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
compare_predictions.py - structure-to-structure agreement between two sets of
OpenFold3 predictions of the same inputs (e.g. a baseline and candidates run
with the same seeds), next to the spread within the first set.

of3_accuracy_comparison.py scores each prediction against the experimental
structure. This compares the predictions with each other: for every (target,
seed, sample) present in both it scores each candidate's structure
against the baseline's, and for scale it scores the baseline against itself
across samples of one seed and across seeds for one sample index. A change
that is small next to the sample and seed spread has not moved the rollouts
off their usual range.

Pair kinds (column `kind`):
  <name>  baseline vs candidate <name>, same target, seed and sample
  sample  baseline vs baseline, same target and seed, different samples
  seed    baseline vs baseline, same target and sample index, different seeds

Metrics per pair (the second structure is scored against the first). Chains are
mapped by OpenStructure's chain mapping (the one compare-structures computes for
lDDT), so copies of identical chains that come out in swapped order are paired
correctly; for the same (target, seed, sample) the by-name pairing is scored
too and kept when it gives the higher lDDT (see ost_metrics):
  primary, from OpenStructure compare-structures (unrounded): lddt (all-atom,
  symmetry-aware) and drmsd (RMS change of interatomic distances within 15 A,
  superposition-free, capped at 5 A per distance; continuous where lDDT is
  flat for tiny changes); also ilddt, tm_score, rmsd (superposed, representative
  atoms), dockq per interface (mean and min);
  for categories with "ligand" in the name, compare-ligand-structures:
  lddt_pli and ligand rmsd (mean over assigned ligands);
  secondary, from the coordinates of the polymer atoms paired under that chain
  mapping: Kabsch RMSD (useful for rigid inputs), per-atom deviation after
  superposition (mean, p95, max), and the AlphaFold3 test's RMSD over atoms
  with pLDDT > 80 in the second structure, with that coverage (the test
  requires >= 0.7); kabsch_rmsd_by_name over all atoms with chains paired by
  name, and n_chains_swapped (polymer chains mapped to a differently named one);
  confidence changes (second - first): mean pLDDT and max |per-atom pLDDT|
  change over the paired atoms, pTM, ipTM, ranking score.
Both structures come from the same query, so residues are aligned by number and
chains of any length are compared. Non-polymer chains (ions, ligands) are not
in OpenStructure's chain mapping and are left out of the secondary coordinate
metrics except kabsch_rmsd_by_name.

Inputs are prediction manifests (schemas.py; confidences from the manifest), or
OpenFold3 predictions directories (the tool's configs/<name>/predictions), read
with the OpenFold3 adapter. pLDDT is read from the B-factor column.

Run with a Python that has numpy, with `ost` on PATH, passed as --ost, or run
through --ost-hook (e.g. 'conda run -n ost'):

  python3 compare_predictions.py --baseline DIR|MANIFEST --candidate [NAME=]DIR|MANIFEST ... \\
    --out-dir OUT [--workers 32] [--max-spread-pairs 4]

Writes OUT/pairs.csv (one row per pair) and OUT/summary.md (per category and
kind: median and 90th percentile). Per-pair OpenStructure outputs are cached
under OUT/ost/, so a rerun only scores new pairs.
"""

import argparse
import csv
import itertools
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from accuracy_ab.adapters.of3 import of3_manifest
from accuracy_ab.envhook import EnvHook
from accuracy_ab.schemas import PredictionRecord, read_manifest

COMPARE_STRUCTURES = Path(__file__).resolve().parents[2] / "scripts" / "ost_compare_structures_unrounded.py"
# mmCIF tokens: quoted strings (atom names like "C1'") or bare words.
TOKEN_RE = re.compile(r"\"[^\"]*\"|'[^']*'|\S+")
PLDDT_CUTOFF = 80.0
OST_TIMEOUT_S = 600
# Part of the cached compare-structures file name; bump when OST_OPTIONS change.
OST_OPTIONS_VERSION = "v5"
# Residues aligned by number (both structures come from the same query); chains of any
# length compared. Without stereochemistry checks: they are meant for models against
# experimental structures, and they can drop a short chain after OpenStructure has mapped
# it, which then fails ("Target chain specified in chain_mapping (E) does not exist").
OST_OPTIONS = ["-rna", "--min-pep-length", "1", "--min-nuc-length", "1", "--lddt-no-stereochecks", "--drmsd"]

SUMMARY_METRICS = [
    "lddt", "drmsd", "ilddt", "dockq_min", "lddt_pli", "ligand_rmsd", "tm_score",
    "kabsch_rmsd", "kabsch_rmsd_by_name", "n_chains_swapped", "dev_p95", "dev_max",
    "plddt80_rmsd", "plddt80_coverage",
    "d_mean_plddt", "max_abs_d_plddt", "d_ptm", "d_iptm", "d_ranking_score",
]
SIMILARITY_METRICS = {"lddt", "tm_score", "dockq_min", "ilddt", "lddt_pli"}


def structure_key(r: PredictionRecord) -> tuple[str, str, int, int]:
    return r.category, r.target, r.seed, r.sample


def find_structures(spec: Path) -> dict[tuple, PredictionRecord]:
    """
    {(category, target, seed, sample): record} of the predicted structures in a
    prediction manifest (a .csv file) or an OpenFold3 predictions directory.
    """
    records = read_manifest(spec) if spec.is_file() else of3_manifest(spec)
    found = {structure_key(r): r for r in records if r.predicted}
    if not found:
        raise SystemExit(f"no predicted structures in {spec}")
    return found


def spread_pairs(structs: dict, kind: str, max_pairs: int) -> list[tuple]:
    """Pairs within one set: same seed (kind 'sample') or same sample index (kind 'seed')."""
    groups: dict[tuple, list] = {}
    for key in sorted(structs):
        cat, target, seed, sample = key
        group = (cat, target, seed) if kind == "sample" else (cat, target, sample)
        groups.setdefault(group, []).append(key)
    pairs = []
    for keys in groups.values():
        pairs += list(itertools.combinations(keys, 2))[:max_pairs]
    return pairs


@dataclass
class Structure:
    """Atoms of one prediction, in file order."""
    ids: list[tuple]        # (seq_id, comp_id, atom_id) within the chain
    chain: np.ndarray       # auth_asym_id per atom (OpenStructure's chain names)
    xyz: np.ndarray         # [n_atoms, 3]
    plddt: np.ndarray       # B-factor column


def read_structure(path: Path) -> Structure:
    """Reads the atom_site records of an OF3 mmCIF."""
    atoms = mmcif_loop(path.read_text().splitlines(), "_atom_site")
    if not atoms:
        raise ValueError(f"no atom_site records in {path}")
    return Structure(
        ids=[(r["label_seq_id"], r["label_comp_id"], r["label_atom_id"]) for r in atoms],
        chain=np.array([r["auth_asym_id"] for r in atoms]),
        xyz=np.array([[float(r[c]) for c in ("Cartn_x", "Cartn_y", "Cartn_z")] for r in atoms]),
        plddt=np.array([float(r["B_iso_or_equiv"]) for r in atoms]),
    )


def kabsch_transform(mobile: np.ndarray, target: np.ndarray):
    """Rotation and centers superposing the points mobile onto target (same order)."""
    mc, tc = mobile.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (target - tc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T, mc, tc


def kabsch_superpose(mobile: np.ndarray, target: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """mobile superposed onto target using the atoms in idx (Kabsch)."""
    rot, mc, tc = kabsch_transform(mobile[idx], target[idx])
    return (mobile - mc) @ rot.T + tc


def paired_polymer_atoms(a: Structure, b: Structure, mapping: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Indices of a's and b's polymer atoms paired under `mapping` ({chain of a: chain of b}, from
    OpenStructure): within each mapped chain pair, atoms with the same residue number, residue
    name and atom name.
    """
    ref, mdl = [], []
    for ca, cb in mapping.items():
        ia, ib = np.flatnonzero(a.chain == ca), np.flatnonzero(b.chain == cb)
        index_b = {b.ids[i]: i for i in ib}
        for i in ia:
            if a.ids[i] in index_b:
                ref.append(i)
                mdl.append(index_b[a.ids[i]])
    if len(ref) < 3:
        raise ValueError(f"only {len(ref)} atoms paired under chain mapping {mapping}")
    return np.array(ref), np.array(mdl)


def deviation_metrics(xyz_a: np.ndarray, xyz_b: np.ndarray) -> tuple[float, np.ndarray]:
    """All-atom Kabsch RMSD of xyz_b onto xyz_a (same atom order) and per-atom deviations."""
    dev = np.linalg.norm(kabsch_superpose(xyz_b, xyz_a, np.arange(len(xyz_a))) - xyz_a, axis=1)
    return float(np.sqrt((dev ** 2).mean())), dev


def coordinate_metrics(a: Structure, b: Structure, mapping: dict[str, str]) -> dict:
    """Secondary metrics from the polymer coordinates, chains paired by `mapping`."""
    if a.ids != b.ids:
        raise ValueError("the two structures have different atoms")
    ref, mdl = paired_polymer_atoms(a, b, mapping)
    xyz_a, plddt_a = a.xyz[ref], a.plddt[ref]
    xyz_b, plddt_b = b.xyz[mdl], b.plddt[mdl]
    rmsd, dev = deviation_metrics(xyz_a, xyz_b)
    out = {"n_atoms": len(xyz_a), "kabsch_rmsd": rmsd,
           "kabsch_rmsd_by_name": deviation_metrics(a.xyz, b.xyz)[0],
           "n_chains_swapped": sum(c != m for c, m in mapping.items()),
           "dev_mean": float(dev.mean()), "dev_p95": float(np.percentile(dev, 95)), "dev_max": float(dev.max())}
    mask = np.flatnonzero(plddt_b > PLDDT_CUTOFF)
    out["plddt80_coverage"] = len(mask) / len(xyz_a)
    if len(mask) >= 3:
        dev80 = np.linalg.norm(kabsch_superpose(xyz_b, xyz_a, mask)[mask] - xyz_a[mask], axis=1)
        out["plddt80_rmsd"] = float(np.sqrt((dev80 ** 2).mean()))
    out["d_mean_plddt"] = float(plddt_b.mean() - plddt_a.mean())
    out["max_abs_d_plddt"] = float(np.abs(plddt_b - plddt_a).max())
    return out


def confidence_metrics(a: PredictionRecord, b: PredictionRecord) -> dict:
    out = {}
    for k in ("ptm", "iptm", "ranking_score"):
        va, vb = getattr(a, k), getattr(b, k)
        out[f"d_{k}"] = vb - va if va is not None and vb is not None else None
    return out


def run_ost(cmd: list[str], out_json: Path) -> dict:
    """Runs an OpenStructure action writing out_json (kept as a cache) and returns it."""
    if not out_json.exists():
        out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_json.with_suffix(".tmp.json")
        proc = subprocess.run([*cmd, "-o", str(tmp)], capture_output=True, text=True, timeout=OST_TIMEOUT_S)
        if proc.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed:\n{proc.stderr[-2000:]}")
        tmp.rename(out_json)
    return json.loads(out_json.read_text())


def mean_or_none(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def mmcif_loop(lines: list[str], category: str) -> list[dict[str, str]]:
    """Rows of one mmCIF loop category (e.g. "_entity") as {item: value}."""
    columns, rows, in_loop = [], [], False
    for line in lines:
        if line.startswith(f"{category}."):
            columns.append(line.split(".", 1)[1].strip())
            in_loop = True
        elif in_loop:
            if line.startswith(("#", "loop_", "_")):
                break
            rows.append(dict(zip(columns, TOKEN_RE.findall(line), strict=True)))
    return rows


def compare_structures(path_a: Path, path_b: Path, out_json: Path, ost: tuple[str, ...], extra: list[str]) -> dict:
    s = run_ost([*ost, str(COMPARE_STRUCTURES), "-m", str(path_b), "-r", str(path_a), "-mf", "cif", "-rf", "cif",
                 "--lddt", "--ilddt", "--dockq", "--tm-score", "--rigid-scores", "--fault-tolerant", *OST_OPTIONS,
                 *extra], out_json)
    if s.get("status") != "SUCCESS":
        raise RuntimeError(f"compare-structures {path_b} vs {path_a}: status {s.get('status')}")
    return s


def ost_metrics(path_a: Path, path_b: Path, cat: str, cache: Path, ost: tuple[str, ...],
                same_sample: bool) -> tuple[dict, dict[str, str]]:
    """
    OpenStructure scores of b against a, and the chain mapping {chain of a: chain of b} used.

    OpenStructure's chain mapping maximizes lDDT heuristically and can settle on an equivalent-
    looking assignment of symmetric copies that is not the best one (seen on protein-DNA targets
    with symmetric copies: lDDT 0.998 and 4-6 chains swapped where pairing by name gives 1.0).
    For the same (target, seed, sample), chains paired by name are also scored and the mapping
    with the higher lDDT (then lower dRMSD) is kept; `chain_mapping_source` records which.
    """
    s = compare_structures(path_a, path_b, cache / f"structures_{OST_OPTIONS_VERSION}.json", ost, [])
    source = "openstructure"
    if same_sample:
        chains = [c for group in s["chem_groups"] for c in group]
        by_name = compare_structures(path_a, path_b, cache / f"structures_by_name_{OST_OPTIONS_VERSION}.json",
                                     ost, ["-c", *(f"{c}:{c}" for c in chains)])
        if (by_name["lddt"], -by_name["drmsd"]) > (s["lddt"], -s["drmsd"]):
            s, source = by_name, "by_name"
    dockq = [d for d in s.get("dockq") or [] if d is not None]
    out = {"lddt": s.get("lddt"), "drmsd": s["drmsd"], "ilddt": s.get("ilddt"), "tm_score": s.get("tm_score"),
           "rmsd": s.get("rmsd"), "dockq_mean": mean_or_none(dockq), "dockq_min": min(dockq) if dockq else None,
           "n_interfaces": len(dockq), "chain_mapping_source": source}
    if "ligand" in cat:
        lig = run_ost([*ost, "compare-ligand-structures", "-m", str(path_b), "-r", str(path_a), "-mf", "cif",
                       "-rf", "cif", "--lddt-pli", "--rmsd", "--fault-tolerant"], cache / "ligands.json")
        out["lddt_pli"] = mean_or_none(x["score"] for x in lig["lddt_pli"]["assigned_scores"])
        out["ligand_rmsd"] = mean_or_none(x["score"] for x in lig["rmsd"]["assigned_scores"])
        out["n_ligands"] = len(lig["rmsd"]["assigned_scores"])
    return out, s["chain_mapping"]


def score_pair(job: tuple) -> dict:
    kind, rec_a, rec_b, out_dir, ost = job
    key_a, key_b = structure_key(rec_a), structure_key(rec_b)
    path_a, path_b = Path(rec_a.model_path), Path(rec_b.model_path)
    cat, target, seed_a, sample_a = key_a
    _, _, seed_b, sample_b = key_b
    tag = f"{target}_s{seed_a}n{sample_a}_s{seed_b}n{sample_b}"
    row = {"kind": kind, "category": cat, "target": target, "seed_a": seed_a, "sample_a": sample_a,
           "seed_b": seed_b, "sample_b": sample_b}
    scores, mapping = ost_metrics(path_a, path_b, cat, out_dir / "ost" / kind / cat / tag, ost,
                                  same_sample=key_a == key_b)
    row.update(scores)
    row.update(coordinate_metrics(read_structure(path_a), read_structure(path_b), mapping))
    row.update(confidence_metrics(rec_a, rec_b))
    return row


def quantiles(values: list) -> str:
    v = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return "-"
    return f"{np.median(v):.3g} / {np.percentile(v, 90):.3g}"


def write_summary(rows: list[dict], path: Path, baseline: Path, candidates: dict[str, Path]) -> None:
    kinds = [*candidates, "sample", "seed"]
    lines = ["# Structure-to-structure agreement", "",
             f"Baseline `{baseline}`; candidates: "
             + ", ".join(f"`{n}` = `{d}`" for n, d in candidates.items())
             + ". Cells: median / 90th percentile over pairs. A candidate's column compares it with the "
             "baseline for the same target, seed and sample; `sample` and `seed` compare the baseline "
             "with itself across samples of one seed and across seeds. `d_*` = second minus first.", ""]
    for cat in sorted({r["category"] for r in rows}):
        lines += [f"## {cat}", "", "| metric | " + " | ".join(kinds) + " |", "| --- |" + " ---: |" * len(kinds)]
        for metric in SUMMARY_METRICS:
            # Similarity scores near 1 are shown as 1 - score so small changes stay visible.
            flip = metric in SIMILARITY_METRICS
            cells = [quantiles([None if r.get(metric) is None else (1 - r[metric] if flip else r[metric])
                                for r in rows if r["category"] == cat and r["kind"] == k])
                     for k in kinds]
            if any(c != "-" for c in cells):
                label = f"1 - {metric}" if flip else metric
                lines.append(f"| `{label}` | " + " | ".join(cells) + " |")
        counts = {k: sum(r["category"] == cat and r["kind"] == k for r in rows) for k in kinds}
        lines += ["", "Pairs: " + ", ".join(f"{k} {n}" for k, n in counts.items()), ""]
    path.write_text("\n".join(lines))


def candidate_name_and_dir(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        name, path = spec.split("=", 1)
        return name, Path(path)
    path = Path(spec)
    if path.suffix == ".csv":
        return path.stem, path
    return (path.parent.name if path.name == "predictions" else path.name), path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, type=Path,
                    help="Prediction manifest (.csv) or OpenFold3 predictions dir of the reference run.")
    ap.add_argument("--candidate", required=True, action="append",
                    help="[NAME=]manifest or predictions dir of a run to compare (repeatable). NAME defaults to "
                         "the manifest's file stem, the config name for <run>/configs/<name>/predictions, or "
                         "the dir name.")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--max-spread-pairs", type=int, default=4,
                    help="At most this many sample (seed) pairs per target and seed (sample index).")
    ap.add_argument("--ost", default="ost", help="OpenStructure launcher for the actions.")
    ap.add_argument("--ost-hook", default="",
                    help="Command prefix that runs --ost in its environment, e.g. 'conda run -n ost'.")
    args = ap.parse_args(argv)

    candidates = dict(candidate_name_and_dir(c) for c in args.candidate)
    if len(candidates) != len(args.candidate) or {"sample", "seed"} & set(candidates):
        raise SystemExit(f"candidate names must be unique and not 'sample' or 'seed': {list(candidates)}")
    base = find_structures(args.baseline)
    jobs = []
    for name, cand_dir in candidates.items():
        cand = find_structures(cand_dir)
        missing = sorted(set(base) ^ set(cand))
        if missing:
            print(f"[compare] {name}: {len(missing)} structures are in only one of the two dirs "
                  f"(skipped), e.g. {missing[:3]}")
        jobs += [(name, base[k], cand[k]) for k in sorted(set(base) & set(cand))]
    for kind in ("sample", "seed"):
        jobs += [(kind, base[a], base[b]) for a, b in spread_pairs(base, kind, args.max_spread_pairs)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ost = EnvHook.parse(args.ost_hook).command(args.ost)
    jobs = [(*j, args.out_dir, tuple(ost)) for j in jobs]
    print(f"[compare] {len(jobs)} pairs with {args.workers} workers", flush=True)

    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(score_pair, jobs, chunksize=4), 1):
            rows.append(row)
            if i % 200 == 0:
                print(f"[compare] {i}/{len(jobs)}", flush=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out_dir / "pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    write_summary(rows, args.out_dir / "summary.md", args.baseline, candidates)
    print(f"[compare] wrote {args.out_dir}/pairs.csv and summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
