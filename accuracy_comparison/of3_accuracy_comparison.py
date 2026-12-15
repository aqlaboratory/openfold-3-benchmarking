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
of3_accuracy_comparison.py - statistical accuracy comparison of two OpenFold3 versions
(e.g. before and after an optimization), using this repository's benchmarking assets.

Uses, unchanged:
  - Benchmark bundles from s3://openfold3-data/benchmarking/prepared_benchmarks/
    (e.g. FB-mini: 27 FoldBench queries, 3 per category, with MSAs/templates/refs)
  - This repository's scoring scripts (scripts/run_ost.py, foldbench_dockq/run_DockQ.py)
  - Optionally, published collated results (e.g. OF3p2) as an extra reference

Adds:
  - Configs: baseline and candidate configurations (git ref or checkout, runner
    overrides, checkpoint, conda env)
  - One-command orchestration: resolve bundle -> inference per config (Slurm or
    local, optionally sharded across GPUs) -> scoring per category -> comparison
  - A per-category outcome (NO DETECTABLE CHANGE / CHANGED, WITHIN MARGIN / IMPROVED /
    INCONCLUSIVE / INCOMPLETE / WORSE): paired (same-seed) changes in the primary metric
    and success rates, each with a target-clustered bootstrap interval judged against a
    fixed one-sided non-inferiority margin; counts of structures not scored or not
    predicted; and a Wasserstein distribution check that labels the outcome
  - A sensitivity mode that measures how often each statistic flags known-bad vs
    harmless changes

This script is the command line over the accuracy_ab package: running OpenFold3
(accuracy_ab/run.py) is OpenFold3-specific; scoring (score.py), analysis
(analyze.py) and the category definitions (categories/foldbench.yml) work on
prediction manifests and score tables (schemas.py) of any model.

Usage (on a Slurm login node, or directly on a GPU machine):

  python3 of3_accuracy_comparison.py run \\
    --bundle   /path/to/bundles/FB-mini \\
    --of3-repo /path/to/openfold-3 \\
    --baseline configs/baseline.yml --candidate configs/candidate.yml \\
    --out-dir  /path/to/runs/my_change \\
    --checkpoint /path/to/checkpoint.pt --conda-sh /path/to/conda.sh \\
    [--account ACCOUNT] [--partition PARTITION] [--module MODULE]

The typical use is checking an optimization: a baseline and a candidate config
that point at two git refs of OpenFold3. Each config gets its own checkout (a git worktree of
--of3-repo), runs inference with that code on PYTHONPATH, and records which
openfold3 package and commit were actually imported.

Config file (YAML), one per code version:

  name: candidate                  # required, used in paths and reports
  git_ref: my-optimization-branch  # commit/branch/tag in --of3-repo (most common)
  pythonpath: /path/to/checkout    # alternative to git_ref: an existing checkout
  conda_env: of3_internal          # optional: a different env (e.g. new deps/extensions)
  checkpoint: /path/to/ckpt.pt     # optional, overrides --checkpoint
  env: {SOME_VAR: "1"}             # optional extra environment variables
  runner_overrides: {...}          # optional, deep-merged into the bundle runner
  extra_checkouts:                 # optional, other code put on PYTHONPATH after OF3
    - package: some_kernels        # import name, recorded in provenance.txt
      repo: /path/to/clone         # checked out at git_ref under <out-dir>/checkouts/,
      git_ref: abc1234             # or instead: path: /path/to/checkout
  matmul_noise: {ulp: 10}          # optional harmless change: noise on matrix products
                                   # (matmul_noise/matmul_noise.py; also seed, ops)

--baseline is the reference code version; each --candidate (repeatable) is compared to it.
--reference-collated additionally compares every config against a published
result set laid out as <dir>/<benchmark>/inference/*/collated.csv.
"""

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd
import yaml

from accuracy_ab import run as of3run
from accuracy_ab.adapters.of3 import of3_manifest
from accuracy_ab.analyze import Arm, analyze_arms, analyze_reference, arm_from_scores, restrict_to_common_targets
from accuracy_ab.bundle import bundle_interfaces, bundle_reference, bundle_target_counts
from accuracy_ab.calibrate import calibrate
from accuracy_ab.categories import (DEFAULT_CATEGORY_FILE, Categories, check_calibration, load_calibration,
                                    load_categories, with_calibration, with_overrides)
from accuracy_ab.envhook import EnvHook
from accuracy_ab.report import report
from accuracy_ab.schemas import (PREDICT, SCORE, SCORE_COLUMNS, PredictionRecord, failure_row, read_score_table,
                                 write_manifest, write_score_table)
from accuracy_ab.score import ScoreSettings, collate, from_collated, run_scorers, unit_name
from accuracy_ab.sensitivity import sensitivity

# Per config, under <out-dir>/configs/<name>/.
MANIFEST = "manifest.csv"
SCORES = "scores.csv"
SCORING_DIR = "scoring"


def score_settings(args) -> ScoreSettings:
    """OpenStructure and DockQ environments: --ost-hook/--dockq-hook, else conda envs from --conda-sh."""
    if not args.conda_sh and not (args.ost_hook and args.dockq_hook):
        raise SystemExit("pass --conda-sh (with --ost-env and --of3-env), or --ost-hook and --dockq-hook")
    ost = EnvHook.parse(args.ost_hook) if args.ost_hook else EnvHook.conda(args.conda_sh, args.ost_env)
    dockq = EnvHook.parse(args.dockq_hook) if args.dockq_hook else EnvHook.conda(args.conda_sh, args.of3_env)
    return ScoreSettings(Path(args.bench_repo).resolve(), ost, dockq, args.workers)


def config_categories(args) -> Categories:
    """The category definitions with --threshold, --success-margin and --calibration applied."""
    categories = with_overrides(load_categories(args.categories), args.threshold, args.success_margin)
    if getattr(args, "calibration", None):
        categories = with_calibration(categories, load_calibration(args.calibration))
    return categories


def read_target_order(path: Path) -> list[tuple[str, str]]:
    """(category, query) rows of a --target-order CSV, in file order."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if not {"category", "query"} <= set(reader.fieldnames or []):
            raise SystemExit(f"{path}: needs columns category and query, has {reader.fieldnames}")
        order = [(row["category"], row["query"]) for row in reader]
    if not order:
        raise SystemExit(f"{path}: no targets")
    return order


def config_manifest(config_dir: Path, pred_root: Path, bundle: Path, samples: int,
                    with_expected: bool) -> list[PredictionRecord]:
    """
    The prediction manifest of a config's predictions. with_expected: also list the
    run's targets (inputs/targets.csv) that are missing for a seed or sample, with
    the failure reason from the job logs.
    """
    expected = seeds = None
    reasons: dict[tuple[str, str], str] = {}
    if with_expected:
        with open(config_dir.parent.parent / "inputs" / "targets.csv", newline="") as f:
            expected = [(row["category"], row["query"]) for row in csv.DictReader(f)]
        runner = yaml.safe_load((config_dir / "runner.yaml").read_text())
        seeds = [int(s) for s in runner["experiment_settings"]["seeds"]]
        reasons = of3run.failure_reasons(config_dir)
    return of3_manifest(pred_root, lambda target: bundle_reference(bundle, target), bundle_interfaces(bundle),
                        expected, seeds, samples, reasons)


def collate_config(config_dir: Path, args) -> None:
    """The config's manifest.csv and scores.csv from all its predictions (sharded: once all shards ran)."""
    of3run.link_shard_predictions(config_dir)
    records = config_manifest(config_dir, config_dir / "predictions", args.bundle, args.samples, with_expected=True)
    write_manifest(records, config_dir / MANIFEST)
    write_score_table(collate(records, load_categories(args.categories), config_dir / SCORING_DIR),
                      config_dir / SCORES)
    print(f"[score] wrote {config_dir / SCORES}")


def score_config(args) -> int:
    """
    phase 'run': per-structure scoring (OpenStructure / DockQ) of the predictions in
    --pred-root, into the config's shared scoring/ folder.
    phase 'collate': the config's manifest.csv and scores.csv from all its predictions.
    phase 'all': both (used when a config runs as a single job).
    """
    config_dir = Path(args.config_dir)
    if args.phase in ("run", "all"):
        pred_root = Path(args.pred_root) if args.pred_root else config_dir / "predictions"
        if not pred_root.exists():
            print(f"[score] no predictions in {pred_root}", file=sys.stderr)
            return 1
        records = config_manifest(config_dir, pred_root, args.bundle, args.samples, with_expected=False)
        run_scorers(records, load_categories(args.categories), config_dir / SCORING_DIR, score_settings(args),
                    args.tag or "main")
    if args.phase in ("collate", "all"):
        collate_config(config_dir, args)
    return 0


def scores_from_collated(config_dir: Path, categories: Categories, records: list[PredictionRecord]) -> pd.DataFrame:
    """A config's score table from collated/<category>.csv, as written by earlier versions of this tool."""
    parts, have = [], set()
    for path in sorted((config_dir / "collated").glob("*.csv")):
        if path.stem in categories:
            have.add(path.stem)
            parts.append(from_collated(path, categories[path.stem], [r for r in records if r.category == path.stem]))
    rest = [failure_row(r.category, r.target, r.seed, r.sample, SCORE if r.predicted else PREDICT,
                        "no collated results" if r.predicted else r.failure)
            for r in records if r.category not in have]
    if rest:
        parts.append(pd.DataFrame(rest, columns=SCORE_COLUMNS))
    return pd.concat(parts, ignore_index=True)


def load_config_arm(out_dir: Path, name: str, categories: Categories, bundle: Path, samples: int) -> Arm:
    """A config's scores: scores.csv, or collated/*.csv of a run made with an earlier version of this tool."""
    config_dir = out_dir / "configs" / name
    if (config_dir / SCORES).exists():
        return arm_from_scores(name, read_score_table(config_dir / SCORES), categories)
    if not (config_dir / "collated").is_dir() or not (config_dir / "predictions").is_dir():
        raise FileNotFoundError(f"{config_dir} has neither {SCORES} nor collated/ and predictions/")
    records = config_manifest(config_dir, config_dir / "predictions", bundle, samples, with_expected=True)
    return arm_from_scores(name, scores_from_collated(config_dir, categories, records), categories)


def reference_arm(ref_dir: Path, label: str, categories: Categories, bundle: Path, wanted: set[str]) -> Arm:
    """Published results (<dir>/<category>/inference/*/collated.csv), restricted to the listed interfaces."""
    listed_raw = bundle_interfaces(bundle)
    parts = []
    for cat in sorted(wanted):
        hits = sorted((ref_dir / cat).glob("inference/*/collated.csv"))
        if not hits:
            continue
        if len(hits) > 1:
            raise SystemExit(f"[reference] several published results for {cat}: {hits}")
        listed: dict[str, set[str]] = {}
        for (c, query), pairs in listed_raw.items():
            if c == cat:
                listed[query] = {unit_name(categories[cat], query, *p.split(",")) for p in pairs.split(";")}
        parts.append(from_collated(hits[0], categories[cat], None, listed))
    if not parts:
        raise SystemExit(f"[reference] no <category>/inference/*/collated.csv under {ref_dir} for {sorted(wanted)}")
    return arm_from_scores(label, pd.concat(parts, ignore_index=True), categories, predicted_known=False)


def analyze(args) -> bool:
    out_dir = Path(args.out_dir)
    names = [yaml.safe_load(Path(a).read_text())["name"] for a in args.configs]
    calib = load_calibration(args.calibration) if args.calibration else {}
    categories = config_categories(args)
    arms = [load_config_arm(out_dir, n, categories, Path(args.bundle), args.samples) for n in names]
    expected = bundle_target_counts(Path(args.bundle))
    if args.common_targets_only:
        arms, expected = restrict_to_common_targets(arms)
    check_calibration(calib, args.calibration, set(arms[0].tables) | {c for c in expected if c in categories})
    comparisons = analyze_arms(arms[0], arms[1:], categories, expected)
    if args.reference_collated:
        label = args.reference_label or Path(args.reference_collated).name
        ref = reference_arm(Path(args.reference_collated), label, categories, Path(args.bundle),
                            {c for a in arms for c in a.tables})
        comparisons += analyze_reference(arms, ref, categories)
    overall = report(out_dir, comparisons, args.threshold)
    if args.no_plots:
        return overall
    try:
        # Inline: matplotlib and seaborn are optional dependencies.
        from accuracy_ab import plots
        tables = {a.name: a.tables for a in arms}
        plots.make_plots(out_dir, arms[0].name, tables, comparisons, args.threshold)
        plots.make_pairplots(out_dir, arms[0].name, tables, comparisons)
    except Exception as e:  # plots are a convenience; never block the verdict
        print(f"[plots] WARNING: plotting failed: {e}")
    return overall


def sensitivity_command(args) -> int:
    names = [args.baseline, *(x.strip() for x in f"{args.harmless},{args.damaged}".split(",") if x.strip())]
    calib = load_calibration(args.calibration) if args.calibration else {}
    categories = config_categories(args)
    arms = {n: load_config_arm(Path(args.out_dir), n, categories, Path(args.bundle), args.samples) for n in names}
    check_calibration(calib, args.calibration, arms[args.baseline].tables)
    return sensitivity(args, arms, categories)


def calibrate_command(args) -> int:
    return calibrate(args, load_categories(args.categories))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--bundle", required=True, type=Path)
        p.add_argument("--bench-repo", type=Path, default=Path(__file__).resolve().parent.parent,
                       help="openfold-3-benchmarking checkout (default: the one containing this script)")
        p.add_argument("--conda-sh", default=None,
                       help="conda.sh to activate the OF3 env (job scripts) and, without hooks, the scoring envs.")
        p.add_argument("--ost-env", default="ost")
        p.add_argument("--of3-env", default="of3_internal")
        p.add_argument("--ost-hook", default=None,
                       help="Command prefix that runs OpenStructure's Python and `ost` (instead of --ost-env), "
                            "e.g. 'apptainer exec ost.sif' or '' for the current environment.")
        p.add_argument("--dockq-hook", default=None,
                       help="Command prefix that runs run_DockQ.py's Python (instead of --of3-env).")
        p.add_argument("--workers", type=int, default=32)
        categories_arg(p)

    def categories_arg(p):
        p.add_argument("--categories", type=Path, default=DEFAULT_CATEGORY_FILE,
                       help="Category definitions: scorer, metrics, success rules, margins.")

    r = sub.add_parser("run", help="Resolve bundle, run every config, score, compare.")
    common(r)
    r.add_argument("--baseline", required=True, help="Config YAML for the baseline (the reference code).")
    r.add_argument("--candidate", action="append", default=[],
                   help="Config YAML for a candidate (the code with your change); repeat to compare several. "
                        "Required unless --no-analysis (which can run the baseline config alone).")
    r.add_argument("--out-dir", required=True, type=Path)
    r.add_argument("--targets", default="all", help="'all', or comma-separated query names and/or categories.")
    r.add_argument("--per-category", type=int, default=None,
                   help="Keep a reproducible random subset of at most N targets per category.")
    r.add_argument("--sample-seed", type=int, default=0, help="Seed for --per-category sampling.")
    r.add_argument("--target-order", type=Path, default=None,
                   help="CSV with columns category,query: the targets to run, in the order to run them "
                        "(instead of --targets). Shards take batches of up to 10 consecutive targets of a "
                        "category round-robin, so every config works through the same order.")
    r.add_argument("--shards", type=int, default=1,
                   help="Split each config's targets into N jobs (one GPU each); results are collated at the end. "
                        "A config's own `shards` overrides this.")
    r.add_argument("--seeds", default="0,1,2,3,4", help="Default matches the published OF3p2 runs.")
    r.add_argument("--samples", type=int, default=5)
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--of3-repo", default=None, help="OpenFold3 git clone used to check out configs' git_ref.")
    r.add_argument("--threshold", type=float, default=0.25,
                   help="Default max ratio per category (overridden per category by --calibration).")
    r.add_argument("--success-margin", type=float, default=0.05,
                   help="Default non-inferiority margin for success rates, e.g. 0.05 = 5 points.")
    r.add_argument("--calibration", default=None, help="calibration.yml from 'of3_accuracy_comparison.py calibrate'.")
    r.add_argument("--reference-collated", default=None, help="Published results dir, e.g. collated/OF3p2")
    r.add_argument("--reference-label", default=None)
    r.add_argument("--account", default=None, help="Slurm account, if your cluster requires one.")
    r.add_argument("--partition", default=None, help="Slurm partition (default: cluster default).")
    r.add_argument("--gres", default="gpu:1")
    r.add_argument("--time", default="06:00:00")
    r.add_argument("--module", default=None, help="Environment module(s) to load in the job (e.g. a GPU toolkit module).")
    r.add_argument("--sbatch-extra", action="append", default=[], help="Extra '#SBATCH' lines, e.g. '--cpus-per-task=64'.")
    r.add_argument("--launcher", choices=["auto", "slurm", "local"], default="auto",
                   help="auto: Slurm if 'sbatch' is available, otherwise run on this machine.")
    r.add_argument("--local-gpus", default=None,
                   help="Local runs only: comma-separated GPU ids to run configs in parallel, e.g. '0,1'.")
    r.add_argument("--analyze-only", action="store_true", help="Skip Slurm; re-run comparison on existing outputs.")
    r.add_argument("--retry-unfinished", action="store_true",
                   help="With --reuse-existing: also re-run shards whose targets did not all finish "
                        "(only the unfinished targets are predicted again).")
    r.add_argument("--reuse-existing", action="store_true",
                   help="Do not re-run configs whose earlier run in --out-dir finished "
                        "(e.g. to add candidates to an earlier run against the same baseline).")
    r.add_argument("--strict", action="store_true", help="Exit 1 unless the overall verdict is PASS (also on INCONCLUSIVE or INCOMPLETE).")
    r.add_argument("--no-analysis", action="store_true",
                   help="Predict and score only; skip the comparison (e.g. for one chunk of targets of a "
                        "longer run, analysed later with --analyze-only).")
    r.add_argument("--no-plots", action="store_true", help="Skip the plots (they take long for many targets).")
    r.add_argument("--common-targets-only", action="store_true",
                   help="Compare only targets that every config has predicted, e.g. to look at a run "
                        "in progress. Coverage and INCOMPLETE then refer to those targets only.")

    c = sub.add_parser("calibrate", help="Derive per-category thresholds from runs of harmless changes.")
    c.add_argument("--out-dir", required=True, type=Path,
                   help="Run directory whose candidates are changes known not to affect accuracy.")
    c.add_argument("--candidates", default=None,
                   help="Comma-separated candidate names to use (default: all candidates in the run).")
    c.add_argument("--factor", type=float, default=2.0)
    c.add_argument("--min-threshold", type=float, default=0.25)
    c.add_argument("--min-margin", type=float, default=0.05)
    c.add_argument("--output", default=None, help="Default: <out-dir>/calibration.yml")
    categories_arg(c)

    v = sub.add_parser("sensitivity", help="Measure how well each statistic flags known-bad vs harmless changes.")
    v.add_argument("--out-dir", required=True, type=Path)
    v.add_argument("--bundle", required=True, type=Path)
    v.add_argument("--baseline", required=True, help="Baseline config name (directory under configs/).")
    v.add_argument("--harmless", required=True, help="Comma-separated names of changes that should not affect accuracy.")
    v.add_argument("--damaged", required=True, help="Comma-separated names of changes known to reduce accuracy.")
    v.add_argument("--calibration", default=None)
    v.add_argument("--threshold", type=float, default=0.25)
    v.add_argument("--success-margin", type=float, default=0.05)
    v.add_argument("--subset-size", type=int, default=3)
    v.add_argument("--samples", type=int, default=5, help="Samples per seed (to read runs with collated/ only).")
    categories_arg(v)

    pq = sub.add_parser("pending", help="(internal) list or write a config's unfinished targets.")
    pq.add_argument("--query-json", required=True)
    pq.add_argument("--pred-dir", required=True)
    pq.add_argument("--samples", type=int, required=True, help="Diffusion samples per (target, seed).")
    pq.add_argument("--seed", type=int, required=True)
    pq.add_argument("--staging", default=None, help="OF3 output dir to promote finished seed folders from.")
    pq.add_argument("--out", default=None)
    pq.add_argument("--list", action="store_true")
    pq.add_argument("--only", default=None)

    s = sub.add_parser("score", help="(internal) score one config's predictions; runs inside the Slurm job.")
    common(s)
    s.add_argument("--config-dir", required=True)
    s.add_argument("--pred-root", default=None, help="Predictions to score (default: <config-dir>/predictions).")
    s.add_argument("--phase", choices=["all", "run", "collate"], default="all")
    s.add_argument("--tag", default=None, help="Shard tag, keeps per-shard files apart.")
    s.add_argument("--name", required=True)
    s.add_argument("--samples", type=int, default=5, help="Samples per (target, seed) the run predicts.")

    args = ap.parse_args()
    if args.cmd == "run":
        args.configs = [args.baseline, *args.candidate]  # baseline first; used throughout
        if not args.candidate and not args.no_analysis:
            ap.error("run needs at least one --candidate (unless --no-analysis)")

    if args.cmd == "score":
        return score_config(args)
    if args.cmd == "calibrate":
        return calibrate_command(args)
    if args.cmd == "sensitivity":
        return sensitivity_command(args)
    if args.cmd == "pending":
        return of3run.pending(args)

    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.bundle = args.bundle.resolve()
    args.bench_repo = args.bench_repo.resolve()
    args.seed_list = [int(x) for x in args.seeds.split(",") if x.strip()]

    if not args.analyze_only:
        cfgs = [yaml.safe_load(Path(a).read_text()) for a in args.configs]
        names = [a["name"] for a in cfgs]
        if len(set(names)) != len(names):
            raise SystemExit("Config names must be unique.")
        settings = {a["name"]: of3run.run_settings(a, args) for a in cfgs}
        for a in cfgs:
            of3run.check_run_settings(args.out_dir / "configs" / a["name"], settings[a["name"]])
        if args.reuse_existing:
            done = [a for a in cfgs if (args.out_dir / "configs" / a["name"] / "DONE").exists()]
            for a in done:
                print(f"[run] reusing existing results for '{a['name']}' (configs/{a['name']}/{SCORES})")
            cfgs = [a for a in cfgs if a not in done]
        for a in cfgs:
            config_dir = args.out_dir / "configs" / a["name"]
            config_dir.mkdir(parents=True, exist_ok=True)
            (config_dir / of3run.RUN_SETTINGS).write_text(yaml.safe_dump(settings[a["name"]], sort_keys=False))
            of3run.prepare_checkout(a, args)
        resolved = of3run.resolve_bundle(args.bundle, args.targets, args.seed_list, args.out_dir,
                                         args.per_category, args.sample_seed, set(load_categories(args.categories)),
                                         read_target_order(args.target_order) if args.target_order else None)
        jobs = {}
        for a in cfgs:
            jobs.update(of3run.write_config_jobs(a, resolved, args, args.out_dir / "configs" / a["name"]))
        print(f"[run] {len(jobs)} job(s) for {len(cfgs)} config(s)", flush=True)
        results = of3run.run_jobs(jobs, args) if jobs else {}
        # Sharded configs: collate once every shard has finished.
        for a in cfgs:
            config_dir = args.out_dir / "configs" / a["name"]
            if not (config_dir / "shards").exists():
                continue
            shard_dirs = sorted(p for p in (config_dir / "shards").iterdir() if p.is_dir())
            unfinished = [p.name for p in shard_dirs if not (p / "DONE").exists()]
            if unfinished:
                print(f"[run] WARNING: '{a['name']}' shards not finished: {unfinished}; collating what exists. "
                      "Re-run the same command with --reuse-existing to retry only those shards.")
            collate_config(config_dir, args)
        bad = {k: v for k, v in results.items() if v != 0}
        if bad:
            print(f"[run] WARNING: configs with a non-zero job exit: {bad} (see configs/<name>/job.*.out); "
                  "comparing whatever was scored.")
        if args.no_analysis:
            return 1 if bad else 0

    overall = analyze(args)
    return 1 if (args.strict and not overall) else 0


if __name__ == "__main__":
    sys.exit(main())
