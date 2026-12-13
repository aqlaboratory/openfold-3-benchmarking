#!/usr/bin/env python3
"""
of3_accuracy_comparison.py - statistical accuracy comparison of two OpenFold3 versions
(e.g. before and after an optimization), using this repository's benchmarking assets.

Uses, unchanged:
  - Benchmark bundles from s3://openfold3-data/benchmarking/prepared_benchmarks/
    (e.g. FB-mini: 27 FoldBench queries, 3 per category, with MSAs/templates/refs)
  - This repository's scoring scripts (scripts/run_ost.py, collate_ppi.py,
    collate_pli.py, foldbench_dockq/run_DockQ.py, collate_DockQ.py)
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

--baseline is the reference code version; each --candidate (repeatable) is compared to it.
--reference-collated additionally compares every config against a published
result set laid out as <dir>/<benchmark>/inference/*/collated.csv.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Benchmark categories -> scorer and primary metric
# ---------------------------------------------------------------------------

OST_PP = "ost_protein_protein"   # run_ost.py mode protein_protein + collate_ppi.py
OST_PL = "ost_protein_ligand"    # run_ost.py mode protein_ligand + collate_pli.py
DOCKQ = "dockq_nucleic"          # run_DockQ.py + collate_DockQ.py
# Antibody-antigen uses OST DockQ (OST_PP) rather than evaluate_abag.py: the latter
# needs ground truth preprocessed to the prediction's atom layout, while bundles ship
# raw PDB assemblies. Comparisons are restricted to the bundle's listed interfaces.

CATEGORY_SCORER = {
    "monomer_protein": OST_PP,
    "monomer_dna": OST_PP,
    "monomer_rna": OST_PP,
    "interface_protein_protein": OST_PP,
    "interface_protein_peptide": OST_PP,
    "interface_antibody_antigen": OST_PP,
    "interface_protein_ligand": OST_PL,
    "interface_protein_dna": DOCKQ,
    "interface_protein_rna": DOCKQ,
}

# Metric used for the overall verdict of each category, plus extra metrics reported.
CATEGORY_METRICS = {
    "monomer_protein": ("lddt_score", ["tm_score"]),
    "monomer_dna": ("lddt_score", ["tm_score"]),
    "monomer_rna": ("lddt_score", ["tm_score"]),
    "interface_protein_protein": ("dockq", ["lddt_score", "tm_score"]),
    "interface_protein_peptide": ("dockq", ["lddt_score", "tm_score"]),
    "interface_antibody_antigen": ("dockq", []),
    "interface_protein_ligand": ("lddt_pli", ["rmsd"]),
    "interface_protein_dna": ("dockq", []),
    "interface_protein_rna": ("dockq", []),
}


# Floor for the within-unit spread that scales the Wasserstein distance, so that a
# near-deterministic unit cannot turn a negligible change into a huge ratio.
MIN_SPREAD = {"rmsd": 0.1, "irmsd": 0.1, "lrmsd": 0.1, "iRMSD": 0.1, "LRMSD": 0.1}  # Angstrom
MIN_SPREAD_DEFAULT = 0.01  # scores on a 0-1 scale (lDDT, DockQ, TM-score, GDT, lDDT-PLI)

# Success-rate checks per category: (label, metric, comparison, cutoff). A drop in
# the candidate's success rate larger than the margin fails the category.
_DOCKQ_SUCCESS = [("DockQ >= 0.23 (acceptable)", "dockq", ">=", 0.23),
                  ("DockQ >= 0.49 (medium)", "dockq", ">=", 0.49)]
SUCCESS_RULES = {
    "interface_protein_protein": _DOCKQ_SUCCESS,
    "interface_protein_peptide": _DOCKQ_SUCCESS,
    "interface_antibody_antigen": _DOCKQ_SUCCESS,
    "interface_protein_dna": _DOCKQ_SUCCESS,
    "interface_protein_rna": _DOCKQ_SUCCESS,
    "interface_protein_ligand": [("ligand RMSD < 2 A", "rmsd", "<", 2.0)],
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def replace_prefix(obj, old: str, new: str):
    if isinstance(obj, str):
        return obj.replace(old, new) if old in obj else obj
    if isinstance(obj, list):
        return [replace_prefix(x, old, new) for x in obj]
    if isinstance(obj, dict):
        return {k: replace_prefix(v, old, new) for k, v in obj.items()}
    return obj


def conda_cmd(conda_sh: str, env: str, cmd: str, extra_env: dict | None = None,
              pythonpath: str | None = None) -> list[str]:
    exports = ""
    for k, v in (extra_env or {}).items():
        exports += f"export {k}={shlex.quote(str(v))}; "
    if pythonpath:
        exports += f"export PYTHONPATH={shlex.quote(pythonpath)}${{PYTHONPATH:+:$PYTHONPATH}}; "
    script = f"source {shlex.quote(conda_sh)} && conda activate {shlex.quote(env)} && {exports}{cmd}"
    return ["bash", "-c", script]


def run(cmd: list[str], cwd: Path | None = None) -> int:
    print(f"[run] {' '.join(cmd) if len(' '.join(cmd)) < 400 else cmd[-1][:400]}", flush=True)
    return subprocess.run(cmd, cwd=cwd).returncode


def preflight_check(args, cfgs: list) -> None:
    """
    Verify that --conda-sh exists and every conda environment that will be
    used (ost and all of3 envs) can be activated, before any checkouts or
    jobs are started.  Raises SystemExit on the first problem found.
    """
    conda_sh = Path(args.conda_sh)
    if not conda_sh.exists():
        raise SystemExit(f"[preflight] --conda-sh not found: {conda_sh}")

    # Collect (label, env_name) pairs — deduplicated but preserving both roles.
    envs: dict[str, str] = {"ost": args.ost_env}
    for cfg in cfgs:
        env = cfg.get("conda_env") or args.of3_env
        envs.setdefault(f"of3 (config '{cfg['name']}')", env)

    failed = []
    for label, env in envs.items():
        rc = subprocess.run(
            conda_cmd(args.conda_sh, env, "python --version"),
            capture_output=True,
        ).returncode
        status = "OK" if rc == 0 else f"FAILED (rc={rc})"
        print(f"[preflight] {label} env '{env}': {status}", flush=True)
        if rc != 0:
            failed.append(f"  {label} env '{env}'")

    if failed:
        raise SystemExit(
            "[preflight] The following conda environments could not be activated:\n"
            + "\n".join(failed)
            + "\nFix or create them (see accuracy_comparison/setup_ost_env.sh for the ost env) "
            "before running."
        )


# ---------------------------------------------------------------------------
# Bundle resolution
# ---------------------------------------------------------------------------

def bundle_original_root(bundle: Path) -> str | None:
    """Absolute root the bundle was resolved against when it was built."""
    resolved = bundle / "runner.resolved.yaml"
    if not resolved.exists():
        return None
    r = yaml.safe_load(resolved.read_text())
    ccd = (r.get("template_preprocessor_settings") or {}).get("ccd_file_path")
    return str(Path(ccd).parent.parent) if ccd else None


def resolve_bundle(bundle: Path, targets: str, seeds: list[int], out_dir: Path,
                   per_category: int | None = None, sample_seed: int = 0) -> dict:
    """
    Returns {category: path_to_query_json} for the selected targets, with all
    bundle paths rewritten to this machine, plus a resolved base runner dict.
    With per_category, keeps a reproducible random subset of at most that many
    targets per category (same subset for the same seed and bundle).
    """
    bundle = bundle.resolve()
    old_root = bundle_original_root(bundle)
    query_src = bundle / ("query.resolved.json" if old_root else "query.json")
    queries = json.loads(query_src.read_text())["queries"]
    if old_root:
        queries = replace_prefix(queries, old_root, str(bundle))

    selection = [line.split(",") for line in (bundle / "selection.csv").read_text().splitlines()[1:] if line]
    category_of = {q.upper(): cat for cat, q in selection}

    wanted = None
    if targets.strip().lower() != "all":
        wanted = set()
        for t in targets.split(","):
            t = t.strip()
            if t in CATEGORY_SCORER:              # a whole category
                wanted |= {q for q, c in category_of.items() if c == t}
            elif t:
                wanted.add(t.upper())

    per_cat: dict[str, dict] = {}
    for name, q in queries.items():
        if wanted is not None and name.upper() not in wanted:
            continue
        cat = category_of.get(name.upper())
        if cat is None:
            print(f"[bundle] WARNING: {name} not in selection.csv, skipping")
            continue
        per_cat.setdefault(cat, {})[name] = q
    if not per_cat:
        raise SystemExit("[bundle] No queries selected.")
    if per_category:
        import random
        for cat in sorted(per_cat):
            names = sorted(per_cat[cat])
            if len(names) > per_category:
                keep = sorted(random.Random(f"{sample_seed}:{cat}").sample(names, per_category))
                per_cat[cat] = {n: per_cat[cat][n] for n in keep}

    query_paths = {}
    qdir = out_dir / "inputs"
    qdir.mkdir(parents=True, exist_ok=True)
    for cat, qs in sorted(per_cat.items()):
        p = qdir / f"query_{cat}.json"
        p.write_text(json.dumps({"seeds": seeds, "queries": qs}, indent=1))
        query_paths[cat] = p
        shown = sorted(qs) if len(qs) <= 12 else sorted(qs)[:12] + ["..."]
        print(f"[bundle] {cat}: {len(qs)} targets {shown}")
    (qdir / "targets.csv").write_text(
        "category,query\n" + "".join(f"{c},{q}\n" for c in sorted(per_cat) for q in sorted(per_cat[c])))

    runner_src = bundle / ("runner.resolved.yaml" if old_root else "runner.yaml")
    runner = yaml.safe_load(runner_src.read_text())
    if old_root:
        runner = replace_prefix(runner, old_root, str(bundle))
    return {"queries": query_paths, "runner": runner}


# ---------------------------------------------------------------------------
# Job per config: inference for every category, then scoring
# ---------------------------------------------------------------------------

def prepare_checkout(cfg: dict, args) -> None:
    """For configs with git_ref: create a worktree of --of3-repo at that ref."""
    ref = cfg.get("git_ref")
    if not ref:
        return
    if cfg.get("pythonpath"):
        raise SystemExit(f"Config '{cfg['name']}': use either git_ref or pythonpath, not both.")
    if not args.of3_repo:
        raise SystemExit(f"Config '{cfg['name']}' has git_ref; pass --of3-repo (an OpenFold3 git clone).")
    repo = Path(args.of3_repo).resolve()
    dest = (args.out_dir / "checkouts" / cfg["name"]).resolve()
    subprocess.run(["git", "-C", str(repo), "fetch", "--quiet", "--all"], check=False)
    if dest.exists():
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", "--detach", ref], check=True)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(repo), "worktree", "add", "--quiet", "--detach", str(dest), ref], check=True)
    commit = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    cfg["pythonpath"] = str(dest)
    cfg["resolved_commit"] = commit
    print(f"[checkout] config '{cfg['name']}': {ref} -> {commit[:12]} at {dest}")


def query_size(q: dict) -> int:
    """Rough cost of a query: residues/nucleotides/atoms over all chain copies."""
    n = 0
    for ch in q.get("chains", []):
        copies = len(ch.get("chain_ids") or [1])
        seq = ch.get("sequence") or ""
        n += copies * (len(seq) if seq else 30)   # ligands: a rough constant
    return max(n, 1)


def shard_assignment(resolved: dict, n_shards: int) -> list[dict[str, list[str]]]:
    """
    Split all (category, query) pairs into n_shards groups of similar total cost
    (largest first, each to the currently lightest shard). Deterministic.
    """
    items = []
    for cat, qpath in sorted(resolved["queries"].items()):
        for name, q in sorted(json.loads(Path(qpath).read_text())["queries"].items()):
            items.append((query_size(q), cat, name))
    items.sort(key=lambda x: (-x[0], x[1], x[2]))
    shards = [{} for _ in range(n_shards)]
    load = [0] * n_shards
    for size, cat, name in items:
        k = min(range(n_shards), key=lambda i: (load[i], i))
        shards[k].setdefault(cat, []).append(name)
        load[k] += size
    return [sh for sh in shards if sh]


def write_config_jobs(cfg: dict, resolved: dict, args, config_dir: Path) -> dict[str, Path]:
    """
    Job scripts for one config: {job_name: script}. With --shards 1, one job runs
    inference and scoring for every target. With more shards, each job handles
    its share of the targets (inference + per-structure scoring); collation runs
    once all shards are done (see collate_config).
    """
    config_dir.mkdir(parents=True, exist_ok=True)
    runner = deep_merge(resolved["runner"], cfg.get("runner_overrides") or {})
    seeds = cfg.get("seeds") or args.seed_list
    if isinstance(seeds, str):
        seeds = [int(x) for x in seeds.split(",") if x.strip()]
    runner.setdefault("experiment_settings", {})["seeds"] = list(seeds)
    runner_path = config_dir / "runner.yaml"
    runner_path.write_text(yaml.safe_dump(runner, sort_keys=False))
    (config_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    ckpt = cfg.get("checkpoint") or args.checkpoint
    env = cfg.get("conda_env") or args.of3_env
    exports = "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in (cfg.get("env") or {}).items())
    if cfg.get("pythonpath"):
        exports += f"export PYTHONPATH={shlex.quote(cfg['pythonpath'])}${{PYTHONPATH:+:$PYTHONPATH}}\n"

    all_queries = {cat: json.loads(Path(p).read_text())["queries"] for cat, p in resolved["queries"].items()}
    n_shards = max(1, args.shards)
    groups = shard_assignment(resolved, n_shards) if n_shards > 1 else [
        {cat: sorted(qs) for cat, qs in all_queries.items()}]
    sharded = len(groups) > 1
    jobs = {}
    for k, group in enumerate(groups):
        tag = f"s{k}" if sharded else ""
        work = config_dir / "shards" / tag if sharded else config_dir
        pred_root = work / "predictions"
        inputs = work / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        if sharded and args.reuse_existing and (work / "DONE").exists():
            if getattr(args, "retry_unfinished", False) and (work / "unpredicted.txt").exists():
                print(f"[run] retrying unfinished targets in shard {cfg['name']}/{tag}")
            else:
                print(f"[run] reusing finished shard {cfg['name']}/{tag}")
                continue
        predict_lines = []
        tool = f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))}"
        expected = len(seeds) * args.samples
        for cat, names in sorted(group.items()):
            qpath = inputs / f"query_{cat}.json"
            qpath.write_text(json.dumps({"seeds": list(seeds),
                                         "queries": {n: all_queries[cat][n] for n in names}}, indent=1))
            pending = f"{tool} pending --query-json {qpath} --pred-dir {pred_root}/{cat} --expected {expected}"
            predict = (f"run_openfold predict --runner_yaml {runner_path} --inference_ckpt_path {ckpt} "
                       f"--output_dir {pred_root}/{cat} --num_diffusion_samples {args.samples} "
                       f"--use_msa_server=False --cluster_environment local")
            # A crash (e.g. a segfault on one large target) ends the whole predict call and
            # loses the targets after it. So: run the unfinished targets, retry the ones
            # still unfinished, then run any left one at a time. Already finished targets
            # (all seeds x samples written) are never re-run, which also makes re-running
            # a failed shard cheap.
            predict_lines.append(textwrap.dedent(f"""\
                echo "=== predict {cat} ({len(names)} targets) ==="
                for attempt in 1 2; do
                  {pending} --out {inputs}/pending_{cat}.json || break
                  echo "--- {cat}: attempt $attempt ---"
                  {predict} --query_json {inputs}/pending_{cat}.json || echo "predict exited with $? (attempt $attempt)"
                done
                for name in $({pending} --list); do
                  echo "--- {cat}: $name alone ---"
                  {pending} --only "$name" --out {inputs}/one_{cat}.json && \\
                    {predict} --query_json {inputs}/one_{cat}.json || echo "predict exited with $? ($name)"
                done
                LEFT=$({pending} --list | tr '\\n' ' ')
                if [ -n "$LEFT" ]; then echo "UNPREDICTED {cat}: $LEFT" | tee -a {work}/unpredicted.txt; FAILED="$FAILED {cat}"; fi
                """))

        score_cmd = (
            f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).resolve()))} score "
            f"--config-dir {config_dir} --pred-root {pred_root} --phase {'run' if sharded else 'all'} "
            f"--tag {tag or 'main'} --bundle {args.bundle} --bench-repo {args.bench_repo} "
            f"--conda-sh {args.conda_sh} --ost-env {args.ost_env} --of3-env {env} "
            f"--workers {args.workers} --name {shlex.quote(cfg['name'])}"
        )
        log_name = f"job.{tag}.%j.out" if sharded else "job.%j.out"
        script = "\n".join([
            "#!/usr/bin/env bash",
            f"#SBATCH --job-name=of3acc-{cfg['name']}{'-' + tag if tag else ''}"[:60],
            *([f"#SBATCH --account={args.account}"] if args.account else []),
            *([f"#SBATCH --partition={args.partition}"] if args.partition else []),
            "#SBATCH --nodes=1",
            f"#SBATCH --gres={args.gres}",
            f"#SBATCH --time={args.time}",
            f"#SBATCH --output={config_dir}/{log_name}",
            f"#SBATCH --error={config_dir}/{log_name}",
            *(f"#SBATCH {x}" for x in args.sbatch_extra),
            "",
            # Environment modules (e.g. a GPU toolkit), only if requested.
            *([f"source /etc/profile; module load {args.module}"] if args.module else []),
            f"source {args.conda_sh}",
            f"conda activate {env}",
            exports,
            "ulimit -c 0   # no core dumps (a crashing run writes several GB each)",
            "# Record exactly which OpenFold3 code this config imports.",
            f"python3 -c 'import openfold3, os; print(\"OF3_IMPORTED_FROM\", os.path.dirname(openfold3.__file__))' "
            f"| tee {work}/provenance.txt",
            f"(cd \"$(python3 -c 'import openfold3, os; print(os.path.dirname(openfold3.__file__))')\" && "
            f"echo OF3_COMMIT $(git rev-parse HEAD 2>/dev/null || echo unknown) "
            f"&& git status --porcelain 2>/dev/null | head -20 | sed 's/^/OF3_DIRTY /') | tee -a {work}/provenance.txt",
            *([f"cp {work}/provenance.txt {config_dir}/provenance.txt"] if sharded else []),
            f"rm -f {work}/unpredicted.txt   # rewritten below for targets that still fail",
            'FAILED=""',
            *predict_lines,
            "echo '=== score ==='",
            score_cmd,
            'SCORE_RC=$?',
            # Targets that still fail after the retries (listed in unpredicted.txt) are a
            # property of the code under test, not of the job; the shard counts as done.
            *([f'if [ $SCORE_RC -eq 0 ]; then touch {work}/DONE; fi'] if sharded else []),
            'if [ -n "$FAILED" ]; then echo "UNPREDICTED_TARGETS_IN:$FAILED"; fi',
            'exit $SCORE_RC',
            "",
        ])
        job = work / "job.sbatch"
        job.write_text(script)
        jobs[f"{cfg['name']}{'/' + tag if tag else ''}"] = job
    return jobs


def link_shard_predictions(config_dir: Path) -> None:
    """Expose every shard's per-query prediction folders under predictions/<category>/."""
    for shard_pred in sorted((config_dir / "shards").glob("s*/predictions")):
        for cat_dir in sorted(p for p in shard_pred.iterdir() if p.is_dir()):
            dest = config_dir / "predictions" / cat_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for q in sorted(p for p in cat_dir.iterdir() if p.is_dir()):
                if q.name == "logs":          # OF3's own log folder, not a target
                    continue
                link = dest / q.name
                if os.path.lexists(link):     # also catches links whose target moved
                    if link.is_symlink() and not link.exists():
                        link.unlink()
                    else:
                        continue
                link.symlink_to(q.resolve())


def submit_all_and_wait(jobs: dict[str, Path]) -> dict[str, int]:
    procs = {name: subprocess.Popen(["sbatch", "--wait", str(p)]) for name, p in jobs.items()}
    for name in procs:
        print(f"[slurm] submitted '{name}' ({jobs[name]}), waiting...", flush=True)
    return {name: p.wait() for name, p in procs.items()}


def run_all_locally(jobs: dict[str, Path], gpus: list[str]) -> dict[str, int]:
    """
    Run each job script directly with bash (the #SBATCH lines are comments).
    Without GPUs listed, jobs run one after another on the visible devices; with
    GPUs listed, up to len(gpus) run at once, each pinned to its own GPU.
    """
    pending, running, results = list(jobs.items()), {}, {}
    slots = gpus or [None]
    while pending or running:
        free = [g for g in slots if g not in running.values()]
        while pending and free:
            name, script = pending.pop(0)
            gpu = free.pop(0)
            env = dict(os.environ)
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu
            log = open(script.parent / "job.local.out", "w")   # script.parent = config or shard folder
            proc = subprocess.Popen(["bash", str(script)], stdout=log, stderr=subprocess.STDOUT, env=env)
            running[proc] = gpu
            proc._of3_name = name
            print(f"[local] started '{name}'" + (f" on GPU {gpu}" if gpu is not None else "")
                  + f"; log: {script.parent / 'job.local.out'}", flush=True)
        for proc in [p for p in running if p.poll() is not None]:
            results[proc._of3_name] = proc.returncode
            print(f"[local] '{proc._of3_name}' finished with exit code {proc.returncode}", flush=True)
            del running[proc]
        if running:
            time.sleep(10)
    return results


def _print_job_log_tail(job_script: Path, n: int = 30) -> None:
    """Print the last n lines of the log file for a failed job."""
    # Local runs write job.local.out in the same directory as the script.
    # Slurm runs write job[.tag].{slurm_id}.out in the config_dir (which is
    # either script.parent for non-sharded jobs, or script.parent.parent.parent
    # for sharded ones).  Search both locations so either launcher is covered.
    search_dirs = {job_script.parent, job_script.parent.parent.parent}
    for d in search_dirs:
        logs = sorted(d.glob("job*.out"), key=lambda f: f.stat().st_mtime, reverse=True)
        if logs:
            log = logs[0]
            lines = log.read_text(errors="ignore").splitlines()
            tail = lines[-n:]
            print(f"  --- last {len(tail)} lines of {log} ---", flush=True)
            for line in tail:
                print(f"  {line}", flush=True)
            return
    print(f"  (no job log found in {job_script.parent})", flush=True)


def run_jobs(jobs: dict[str, Path], args) -> dict[str, int]:
    launcher = args.launcher
    if launcher == "auto":
        launcher = "slurm" if shutil.which("sbatch") else "local"
    if launcher == "slurm":
        return submit_all_and_wait(jobs)
    gpus = [g.strip() for g in (args.local_gpus or "").split(",") if g.strip()]
    return run_all_locally(jobs, gpus)


# ---------------------------------------------------------------------------
# Scoring (runs inside the Slurm job) - calls openfold-3-benchmarking scripts
# ---------------------------------------------------------------------------

_AMC_FLAG = None


def ost_amc_flag(args) -> str:
    """LDDT-PLI 'add model contacts' flag of the installed OST (renamed after OST 2.8)."""
    global _AMC_FLAG
    if _AMC_FLAG is None:
        out = subprocess.run(conda_cmd(args.conda_sh, args.ost_env, "ost compare-ligand-structures --help"),
                             capture_output=True, text=True)
        _AMC_FLAG = ("--lddt-pli-add-mdl-contacts" if "--lddt-pli-add-mdl-contacts" in (out.stdout + out.stderr)
                     else "--lddt-pli-amc")
    return _AMC_FLAG


def score_config(args) -> int:
    """
    phase 'run': per-structure scoring (OpenStructure / DockQ) of the predictions in
    --pred-root, written into the config's shared ost/ and dockq/ folders.
    phase 'collate': collate all per-structure scores of the config into collated/.
    phase 'all': both (used when a config runs as a single job).
    """
    config_dir = Path(args.config_dir)
    repo = Path(args.bench_repo)
    refs = Path(args.bundle) / "references"
    pred_root = Path(args.pred_root) if args.pred_root else config_dir / "predictions"
    if args.phase == "collate":
        link_shard_predictions(config_dir)
        pred_root = config_dir / "predictions"
    do_run, do_collate = args.phase in ("run", "all"), args.phase in ("collate", "all")
    tag = args.tag or "main"
    collated = config_dir / "collated"
    collated.mkdir(parents=True, exist_ok=True)
    rc_total = 0
    if not pred_root.exists():
        print(f"[score] WARNING: no predictions in {pred_root}")
        return 1

    for cat_dir in sorted(p for p in pred_root.iterdir() if p.is_dir()):
        cat = cat_dir.name
        scorer = CATEGORY_SCORER.get(cat)
        out_csv = collated / f"{cat}.csv"
        rc = 0
        if scorer in (OST_PP, OST_PL):
            mode = "protein_protein" if scorer == OST_PP else "protein_ligand"
            ref_dir = refs
            if scorer == OST_PL:
                # collate_pli.py parses "<q>_seed_<s>_sample_<n>_reference_<a>_<b>.json";
                # expose references as "<q>_assembly1.cif" so the stem has that shape.
                ref_dir = config_dir / "refs_pl"
                ref_dir.mkdir(exist_ok=True)
                for r in refs.glob("*.cif"):
                    link = ref_dir / r.name.replace("-", "_")
                    try:
                        link.symlink_to(r)
                    except FileExistsError:   # another shard made it
                        pass
            ost_cfg = config_dir / f"ost_{mode}_{tag}.yml"
            ost_cfg.write_text(yaml.safe_dump({
                "mode": mode, "n_processes": args.workers, "chunksize": 1,
                "ref_ext": "cif", "skip_existing": True,
                # OF3 model files have no SEQRES; OST >= 2.9 needs fault-tolerant mode
                "fault_tolerant": True,
                # RMSD / GDT-TS / GDT-HA (superposition-based), for reporting and pairplots.
                **({"rigid_scores": True} if mode == "protein_protein" else {}),
                **({"lddt_pli": True, "rmsd": True, "use_amc": True,
                    "amc_flag": ost_amc_flag(args)} if mode == "protein_ligand" else {}),
            }))
            if do_run:
                rc |= run(conda_cmd(args.conda_sh, args.ost_env,
                    f"python3 {repo}/scripts/run_ost.py --pred-dir {cat_dir} --ref-dir {ref_dir} "
                    f"--output-dir {config_dir}/ost/{cat} --runner-yml {ost_cfg} "
                    f"--log-dir {config_dir}/ost_logs/{cat}/{tag}"))
            if do_collate:
                collate = "collate_ppi.py" if scorer == OST_PP else "collate_pli.py"
                rc |= run(conda_cmd(args.conda_sh, args.ost_env,
                    f"python3 {repo}/scripts/{collate} --ost_dir {config_dir}/ost/{cat} --pred_dir {cat_dir} "
                    f"--output_csv {out_csv} --method_name {shlex.quote(args.name)}"))
        elif scorer == DOCKQ:
            if do_run:
                tmp = config_dir / f"tmp_dockq_{tag}"
                tmp.mkdir(exist_ok=True)
                rc |= run(conda_cmd(args.conda_sh, args.of3_env,
                    f"python3 run_DockQ.py --model_cif_dir {cat_dir} --reference_cif_dir {refs} "
                    f"--output_dir {config_dir}/dockq/{cat} --num_workers {args.workers} --skip_existing --tmp_dir {tmp}"),
                    cwd=repo / "scripts" / "foldbench_dockq")
            if do_collate:
                rc |= run(conda_cmd(args.conda_sh, args.of3_env,
                    f"python3 {repo}/scripts/collate_DockQ.py --dockq_outdir {config_dir}/dockq/{cat} "
                    f"--prediction_outdir {cat_dir} --output_file {out_csv}"))
        else:
            print(f"[score] WARNING: no scorer for category {cat}, skipping")
            continue
        if rc != 0:
            print(f"[score] WARNING: scoring {cat} returned {rc}")
        rc_total |= rc
    return rc_total


# ---------------------------------------------------------------------------
# Normalization + statistics
# ---------------------------------------------------------------------------

# Metrics shown in the pairplots per scorer (whichever are present in the collated CSV).
PAIRPLOT_METRICS = {
    OST_PP: ["dockq", "ilddt", "lddt_score", "tm_score", "rmsd", "oligo_gdtts", "oligo_gdtha", "irmsd", "lrmsd"],
    OST_PL: ["lddt_pli", "rmsd"],
    DOCKQ: ["dockq", "f1", "iRMSD", "LRMSD"],
}


# Column holding the model's sample ranking score, per collator.
RANKING_COLUMNS = ["sample_ranking_score", "ranking_score", "aggregate_score"]

# Equivalence margins for the primary metrics: the largest change in a category's
# mean that still counts as "no change". Fixed up front (can be overridden per
# category in the calibration file); not derived from the data being tested.
EQUIVALENCE_MARGIN = {"lddt_score": 0.02, "dockq": 0.05, "lddt_pli": 0.05}
EQUIVALENCE_MARGIN_DEFAULT = 0.05


def load_collated(path: Path, category: str):
    """Collated CSV (any of the benchmarking collators) -> per-unit long table."""
    import pandas as pd
    d = pd.read_csv(path)
    d = d.rename(columns={"seed_number": "seed", "sample_number": "sample"})
    d["target"] = d["pdbid"].astype(str).str.upper()
    primary, extra = CATEGORY_METRICS[category]
    metrics = [m for m in [primary, *extra] if m in d.columns]
    # "unit" = what a distribution is computed over: the target for per-structure
    # metrics, the target+interface (or ligand) for interface metrics.
    if "ref_interface" in d.columns and primary in ("dockq", "lddt_pli"):
        d["unit"] = d["target"] + ":" + d["ref_interface"].astype(str)
    else:
        d["unit"] = d["target"]
        d = d.drop_duplicates(subset=["target", "seed", "sample"])
    d["category"] = category
    extra_cols = [m for m in PAIRPLOT_METRICS.get(CATEGORY_SCORER.get(category), [])
                  if m in d.columns and m not in metrics]
    for m in metrics + extra_cols:
        d[m] = pd.to_numeric(d[m], errors="coerce")
    # The model's own sample ranking score (used to pick the top-ranked sample).
    rank_col = next((c for c in RANKING_COLUMNS if c in d.columns), None)
    d["rank_score"] = pd.to_numeric(d[rank_col], errors="coerce") if rank_col else float("nan")
    return d[["category", "unit", "target", "seed", "sample", *metrics, *extra_cols, "rank_score"]], primary, metrics


def compare(cand, base, metrics, threshold):
    """Per metric: mean per-unit Wasserstein (W1) distance between candidate and baseline, scaled by within-unit spread."""
    import pandas as pd
    from scipy.stats import wasserstein_distance
    rows, unit_rows = [], []
    common = sorted(set(cand["unit"]) & set(base["unit"]))
    primary = metrics[0]
    base_units = set(base.loc[base[primary].notna(), "unit"]) if primary in base.columns else set()
    cand_units = set(cand.loc[cand[primary].notna(), "unit"]) if primary in cand.columns else set()
    missing = sorted(base_units - cand_units)
    for m in metrics:
        if m not in cand.columns or m not in base.columns:
            continue
        w2 = {}
        for u in common:
            a = cand.loc[cand["unit"] == u, m].dropna()
            b = base.loc[base["unit"] == u, m].dropna()
            if len(a) and len(b):
                w2[u] = wasserstein_distance(a, b)
        if not w2:
            continue
        # Yardstick: the baseline's spread (a collapsed candidate must not shrink it),
        # floored so near-deterministic units cannot blow up the ratio.
        std_b = base[base["unit"].isin(w2)].groupby("unit")[m].std().mean()
        floor = MIN_SPREAD.get(m, MIN_SPREAD_DEFAULT)
        scale = max(std_b if pd.notna(std_b) else 0.0, floor)
        mean_w2 = sum(w2.values()) / len(w2)
        ratio = mean_w2 / scale
        rows.append({
            "metric": m, "n_units": len(w2),
            "cand_mean": cand.loc[cand["unit"].isin(w2), m].mean(),
            "base_mean": base.loc[base["unit"].isin(w2), m].mean(),
            "mean_unit_wasserstein": mean_w2, "within_unit_std": scale,
            "ratio": ratio, "threshold": threshold, "w1_changed": bool(ratio > threshold),
        })
        for u, v in w2.items():
            r = v / scale
            unit_rows.append({"metric": m, "unit": u, "wasserstein": v,
                              "cand_mean": cand.loc[cand["unit"] == u, m].mean(),
                              "base_mean": base.loc[base["unit"] == u, m].mean(),
                              "ratio": r, "flagged": r > threshold})
    return rows, unit_rows, missing


def _scored_keys(df, unit: str, metric: str) -> set:
    """(seed, sample) of the structures of `unit` that have a value for `metric`."""
    if df is None or metric not in df.columns:
        return set()
    d = df[(df["unit"] == unit) & df[metric].notna()]
    return set(zip(d["seed"], d["sample"]))


# Minimum number of distinct targets compared in a category before it can pass.
# With fewer, a bootstrap interval is unreliable (and identical results on two or
# three targets would otherwise look like a confident pass), so the category is
# INCONCLUSIVE ("screen only") unless it is clearly WORSE.
MIN_TARGETS = 10
N_BOOT = 10000
# Prediction structures the scorer could score for the baseline but not for the
# candidate (net of the reverse), as a fraction of the baseline's: above this the
# category is WORSE. Scorer drops are deterministic given the structure, so this is a
# count, not an estimate.
MAX_UNSCORED_FRACTION = 0.02
# Two-sided 97.5% Student t quantiles, df 1..30 (df > 30 -> normal).
# Hardcoded to avoid a scipy import in the hot bootstrap path; equivalent to
# scipy.stats.t.ppf(0.975, df) for df in range(1, 31).
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
         2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
         2.052, 2.048, 2.045, 2.042]


def _unit_target(unit) -> str:
    return str(unit).split(":")[0]


def endpoint_decision(effect: float, lo: float, hi: float, margin: float) -> str:
    """
    One decision rule for every endpoint (mean change, top-ranked sample, success
    rates), one-sided because only losses fail:
      WORSE        - the whole 95% interval is below -margin, or the estimate is
                     below -margin and the interval excludes 0
      IMPROVED     - the mirror image above +margin
      PASS         - the interval's lower bound is at or above -margin (non-inferior)
      INCONCLUSIVE - otherwise
    """
    if hi < -margin or (effect < -margin and hi < 0):
        return "WORSE"
    if lo > margin or (effect > margin and lo > 0):
        return "IMPROVED"
    if lo >= -margin:
        return "PASS"
    return "INCONCLUSIVE"


def clustered_endpoint(diffs: dict, margin: float, rng=None, n_boot: int = N_BOOT) -> dict | None:
    """
    diffs: {unit: per-seed differences (candidate - baseline)}. The estimate is the
    mean over units of each unit's mean over seeds. The 95% interval comes from a
    bootstrap that resamples targets, each entering with its units' seed means (all
    interfaces of a target together, so they are not treated as independent
    evidence; seed noise is already inside the per-target means, so seeds are not
    resampled again). With few targets a plain percentile interval is too narrow, so
    its half-widths are scaled by sqrt(n/(n-1)) * t(0.975, n-1) / 1.96. One-sided,
    each bound is a 97.5% bound. Fewer than 2 targets gives no interval.
    """
    import numpy as np
    rng = rng if rng is not None else np.random.default_rng(0)
    units = [u for u in sorted(diffs) if len(diffs[u])]
    if not units:
        return None
    arrays = [np.asarray(diffs[u], float) for u in units]
    effect = float(np.mean([a.mean() for a in arrays]))
    targets = sorted({_unit_target(u) for u in units})
    t_index = {t: i for i, t in enumerate(targets)}
    n_t = len(targets)
    unit_means = np.array([a.mean() for a in arrays])
    member = np.zeros((len(units), n_t))
    for j, u in enumerate(units):
        member[j, t_index[_unit_target(u)]] = 1.0
    target_sums = unit_means @ member                     # (n_targets,)
    units_per_target = member.sum(axis=0)                 # (n_targets,)
    if n_t < 2:
        lo = hi = float("nan")
    else:
        counts = rng.multinomial(n_t, np.full(n_t, 1.0 / n_t), size=n_boot)
        boots = (counts @ target_sums) / (counts @ units_per_target)
        q_lo, q_hi = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
        k = np.sqrt(n_t / (n_t - 1)) * (_T975[n_t - 2] if n_t - 1 <= 30 else 1.96) / 1.96
        # Every endpoint here is a difference of quantities in [0, 1] (lDDT, DockQ,
        # lDDT-PLI, rates), so the change itself lies in [-1, 1].
        lo = max(effect + (q_lo - effect) * k, -1.0)
        hi = min(effect + (q_hi - effect) * k, 1.0)
    return {"effect": effect, "lo": lo, "hi": hi, "margin": margin,
            "n_targets": n_t, "n_units": len(units), "n_pairs": int(sum(len(a) for a in arrays)),
            "verdict": endpoint_decision(effect, lo, hi, margin),
            "significant_loss": bool(hi < 0)}   # NaN bounds compare False -> INCONCLUSIVE


def _values_by_key(df, unit: str, metric: str) -> dict:
    if df is None or metric not in df.columns:
        return {}
    d = df[(df["unit"] == unit) & df[metric].notna()]
    return dict(zip(zip(d["seed"], d["sample"]), d[metric]))


def success_rates(cand, base, category: str, margin: float, rng=None, n_boot: int = N_BOOT) -> list[dict]:
    """
    Paired success-rate endpoints, judged with the same clustered bootstrap and rule
    as the mean change (see endpoint_decision):

    - "structures scored": per unit and seed, the fraction of the structures the
      baseline could score that the candidate could score too. A scorer drops a
      structure when it cannot match the ligand or interface to the reference; a
      shortfall means worse structures and would otherwise inflate averages.
    - each success rule of the category (e.g. DockQ >= 0.23): per unit and seed, the
      fraction of the baseline-scored structures that succeed, in each config.
      Structures the candidate could not score count as unsuccessful.

    Rates are averaged over units; each change gets a 95% interval.
    """
    import numpy as np
    rng = rng if rng is not None else np.random.default_rng(1)
    out = []
    units = sorted(set(base["unit"]))
    if not units:
        return out

    def by_seed(keys):
        groups = {}
        for sd, sm in keys:
            groups.setdefault(sd, []).append((sd, sm))
        return groups

    primary = CATEGORY_METRICS[category][0]
    if primary in base.columns:
        # Structures predicted by both (rows present in both tables after alignment)
        # that one config could score and the other could not. A count, judged
        # against MAX_UNSCORED_FRACTION; the interval is shown for information.
        diffs, lost_units = {}, []
        lost_tot = gained_tot = b_tot = 0
        n_targets = set()
        for u in units:
            b_keys = _scored_keys(base, u, primary)
            if not b_keys:
                continue
            present = set(zip(base.loc[base["unit"] == u, "seed"], base.loc[base["unit"] == u, "sample"]))
            c_keys = _scored_keys(cand, u, primary) & present
            lost, gained = len(b_keys - c_keys), len(c_keys - b_keys)
            lost_tot += lost; gained_tot += gained; b_tot += len(b_keys)
            n_targets.add(_unit_target(u))
            diffs[u] = [(sum(k in c_keys for k in ks) - len(ks)) / len(ks) for ks in by_seed(b_keys).values()]
            if lost:
                lost_units.append(f"{u} {lost}/{len(b_keys)} lost")
        if b_tot:
            net = (gained_tot - lost_tot) / b_tot
            ep = clustered_endpoint(diffs, MAX_UNSCORED_FRACTION, rng, n_boot) or {}
            out.append({"rule": "structures scored", "base_rate": 1.0, "cand_rate": 1.0 + net, "diff": net,
                        "lo": ep.get("lo", float("nan")), "hi": ep.get("hi", float("nan")),
                        "margin": MAX_UNSCORED_FRACTION,
                        "verdict": "WORSE" if net < -MAX_UNSCORED_FRACTION else "PASS",
                        "n_targets": len(n_targets), "significant_loss": lost_tot > 0,
                        "lost": lost_tot, "gained": gained_tot, "detail": ", ".join(lost_units)})

    for label, metric, op, cutoff in SUCCESS_RULES.get(category, []):
        if metric not in base.columns:
            continue
        diffs, b_rates, c_rates = {}, [], []
        for u in units:
            b_vals = _values_by_key(base, u, metric)
            if not b_vals:
                continue
            c_vals = _values_by_key(cand, u, metric)

            def ok(v):
                return (v >= cutoff) if op == ">=" else (v < cutoff)

            per_seed, b_all, c_all = [], [], []
            for ks in by_seed(b_vals.keys()).values():
                b_frac = sum(ok(b_vals[k]) for k in ks) / len(ks)
                c_frac = sum(ok(c_vals[k]) for k in ks if k in c_vals) / len(ks)   # unscored = unsuccessful
                per_seed.append(c_frac - b_frac)
                b_all.append(b_frac)
                c_all.append(c_frac)
            diffs[u] = per_seed
            b_rates.append(float(np.mean(b_all)))
            c_rates.append(float(np.mean(c_all)))
        ep = clustered_endpoint(diffs, margin, rng, n_boot)
        if ep:
            b, c = float(np.mean(b_rates)), float(np.mean(c_rates))
            out.append({"rule": label, "base_rate": b, "cand_rate": c, "diff": c - b,
                        "lo": ep["lo"], "hi": ep["hi"], "margin": margin, "verdict": ep["verdict"],
                        "n_targets": ep["n_targets"], "significant_loss": ep["significant_loss"], "detail": ""})
    return out


def _paired_blocks(cand, base, metric, seeds=None):
    """
    {unit: [(base_values, cand_values, base_top1, cand_top1) per seed]} for units and
    seeds both runs scored. Baseline and candidate share seeds, so seed s of one run
    is paired with seed s of the other.
    """
    import numpy as np
    out = {}
    if cand is None or metric not in cand.columns or metric not in base.columns:
        return out
    b_all = base.dropna(subset=[metric])
    c_all = cand.dropna(subset=[metric])
    if seeds is not None:
        b_all = b_all[b_all["seed"].isin(seeds)]
        c_all = c_all[c_all["seed"].isin(seeds)]
    bg = {k: g for k, g in b_all.groupby(["unit", "seed"])}
    cg = {k: g for k, g in c_all.groupby(["unit", "seed"])}
    b_full = {k: g for k, g in base.groupby(["unit", "seed"])}
    c_full = {k: g for k, g in cand.groupby(["unit", "seed"])}
    for (u, sd) in sorted(set(bg) & set(cg)):
        b, c = bg[(u, sd)], cg[(u, sd)]

        def top1(g_all):
            # The top-ranked sample among everything the config predicted; if that
            # sample could not be scored, top-1 is NaN (handled as unknown, not
            # replaced by the next-ranked sample).
            r = g_all["rank_score"]
            if not r.notna().any():
                return float("nan")
            best = g_all.loc[r.idxmax()]
            return float(best[metric]) if best[metric] == best[metric] else float("nan")

        out.setdefault(u, []).append((b[metric].to_numpy(float), c[metric].to_numpy(float),
                                      top1(b_full[(u, sd)]), top1(c_full[(u, sd)])))
    return out


def _w1(a, b):
    import numpy as np
    # Equal-length fast path avoids scipy overhead; this is called ~1000 times
    # per category inside the permutation loop, so the speedup is meaningful.
    if len(a) == len(b):
        return float(np.mean(np.abs(np.sort(a) - np.sort(b))))
    from scipy.stats import wasserstein_distance
    return float(wasserstein_distance(a, b))


def paired_tests(cand, base, metric, margin, alpha=0.05, n_perm=2000, n_boot=N_BOOT, seeds=None, seed=0):
    """
    Statistics that use the seed pairing between baseline and candidate.

    - mean endpoint (primary): per unit and seed, the change in the metric averaged
      over samples; estimate, 95% clustered bootstrap interval (targets, then seeds)
      and verdict from endpoint_decision.
    - top-1 endpoint (reported, does not gate): the same on the top-ranked sample per
      seed, with the same bootstrap and the same rule, so the two are comparable.
      ci_width_ratio = top-1 interval width / mean interval width.
    - p_mean: sign-flip permutation p-value of the mean change, flipping whole
      targets (informational).
    - p_w1: permutation p-value of the mean per-unit Wasserstein distance, swapping
      baseline and candidate per unit and seed (informational).
    """
    import numpy as np
    blocks = _paired_blocks(cand, base, metric, seeds)
    if not blocks:
        return None
    rng = np.random.default_rng(seed)
    units = sorted(blocks)
    diffs = {u: [c.mean() - b.mean() for b, c, _, _ in blocks[u]] for u in units}
    mean_ep = clustered_endpoint(diffs, margin, rng, n_boot)

    # Top-1: if one arm's top-ranked sample could not be scored, it counts as the
    # worst possible score (0 for these 0-1 metrics); if neither could, the seed is skipped.
    top_diffs, top_unscored = {}, {"base": 0, "cand": 0}
    for u in units:
        t = []
        for _, _, bt, ct in blocks[u]:
            b_ok, c_ok = np.isfinite(bt), np.isfinite(ct)
            top_unscored["base"] += int(not b_ok)
            top_unscored["cand"] += int(not c_ok)
            if b_ok or c_ok:
                t.append((ct if c_ok else 0.0) - (bt if b_ok else 0.0))
        if t:
            top_diffs[u] = t
    top_ep = clustered_endpoint(top_diffs, margin, rng, n_boot) if top_diffs else None

    # Sign-flip permutation over targets.
    per_unit_mean = {u: float(np.mean(diffs[u])) for u in units}
    targets = sorted({_unit_target(u) for u in units})
    contrib = np.array([sum(per_unit_mean[u] for u in units if _unit_target(u) == t) for t in targets]) / len(units)
    obs = abs(float(contrib.sum()))
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(targets)))
    null = np.abs(flips @ contrib)
    p_mean = float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm))

    # Paired permutation test of the mean per-unit W1: swap whole seed blocks.
    def mean_w1(swaps):
        tot = 0.0
        for ui, u in enumerate(units):
            bs, cs = [], []
            for si, (b, c, _, _) in enumerate(blocks[u]):
                if swaps is not None and swaps[ui][si]:
                    b, c = c, b
                bs.append(b); cs.append(c)
            tot += _w1(np.concatenate(cs), np.concatenate(bs))
        return tot / len(units)
    w_obs = mean_w1(None)
    n_w = min(n_perm, 1000)
    w_null = np.array([mean_w1([rng.random(len(blocks[u])) < 0.5 for u in units]) for _ in range(n_w)])
    p_w1 = float((1 + np.sum(w_null >= w_obs - 1e-12)) / (1 + n_w))

    nan = float("nan")
    width = mean_ep["hi"] - mean_ep["lo"]
    return {"metric": metric, "margin": margin,
            "n_targets": mean_ep["n_targets"], "n_units": mean_ep["n_units"], "n_pairs": mean_ep["n_pairs"],
            "effect": mean_ep["effect"], "effect_lo": mean_ep["lo"], "effect_hi": mean_ep["hi"],
            "paired_verdict": mean_ep["verdict"], "significant_loss": mean_ep["significant_loss"],
            "identical": bool(all(np.array_equal(np.sort(b), np.sort(c)) for u in units for b, c, _, _ in blocks[u])),
            "p_mean": p_mean, "mean_w1": w_obs, "p_w1": p_w1,
            "top1_effect": top_ep["effect"] if top_ep else nan,
            "top1_lo": top_ep["lo"] if top_ep else nan, "top1_hi": top_ep["hi"] if top_ep else nan,
            "top1_verdict": top_ep["verdict"] if top_ep else "NO DATA",
            "ci_width_ratio": ((top_ep["hi"] - top_ep["lo"]) / width) if top_ep and width > 0 else nan,
            "top1_unscored_base": top_unscored["base"], "top1_unscored_cand": top_unscored["cand"]}


def load_calibration(path: str | None) -> dict:
    if not path:
        return {}
    return (yaml.safe_load(Path(path).read_text()) or {}).get("categories", {})


def bundle_interfaces(bundle: Path) -> dict[str, set[str]]:
    """
    Interfaces of interest per category from the bundle's metadata.csv, as units
    ("<QUERY>:<chains>"). Chain pairs are sorted (matching collate_ppi/collate_DockQ);
    for protein-ligand the unit is the ligand chain (matching collate_pli).
    """
    import pandas as pd
    path = bundle / "metadata.csv"
    if not path.exists():
        return {}
    meta = pd.read_csv(path, dtype=str).fillna("")
    out: dict[str, set[str]] = {}
    for _, r in meta.iterrows():
        cat, q = r["group"], r["query"].upper()
        c1, c2 = r.get("interface_chain_1", ""), r.get("interface_chain_2", "")
        if not c1 or not c2:
            continue
        key = c2 if CATEGORY_SCORER.get(cat) == OST_PL else "".join(sorted(c1 + c2))
        out.setdefault(cat, set()).add(f"{q}:{key}")
    return out


def restrict_to_interfaces(tables: dict, allowed: dict) -> dict:
    out = {}
    for cat, (df, primary, metrics) in tables.items():
        keep = allowed.get(cat)
        if keep and primary in ("dockq", "lddt_pli"):
            units = df["unit"].astype(str)
            if CATEGORY_SCORER.get(cat) != OST_PL:
                # normalise chain-pair order, e.g. "7WKP:BA" -> "7WKP:AB"
                units = units.map(lambda u: u.split(":")[0] + ":" + "".join(sorted(u.split(":")[1])))
            df = df.assign(unit=units)
            dropped = sorted(set(df["unit"]) - keep)
            if dropped:
                print(f"[analyze] {cat}: ignoring interfaces not listed in the bundle: {dropped}")
            df = df[df["unit"].isin(keep)]
        out[cat] = (df, primary, metrics)
    return out


def load_config_tables(config_dir: Path) -> dict:
    tables = {}
    for csv in sorted((config_dir / "collated").glob("*.csv")):
        cat = csv.stem
        if cat in CATEGORY_METRICS:
            tables[cat] = load_collated(csv, cat)
    return tables


_MODEL_FILE = None


def load_predicted(config_dir: Path) -> dict[str, set] | None:
    """
    {category: {(TARGET, seed, sample)}} for every structure the config's inference
    wrote, whether or not it could be scored. None if there is no predictions folder
    (e.g. a published result set).
    """
    import re
    global _MODEL_FILE
    _MODEL_FILE = _MODEL_FILE or re.compile(r"^(.*)_seed_(\d+)_sample_(\d+)_model\.cif$")
    root = config_dir / "predictions"
    if not root.exists():
        return None
    out = {}
    for cat_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        found = set()
        for f in cat_dir.glob("*/seed_*/*_model.cif"):
            m = _MODEL_FILE.match(f.name)
            if m:
                found.add((m.group(1).upper(), int(m.group(2)), int(m.group(3))))
        out[cat_dir.name] = found
    return out


# A candidate that could not predict more than this fraction of the structures the
# baseline predicted (in a category) is INCOMPLETE: too much is missing to judge.
MAX_UNPREDICTED_FRACTION = 0.02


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
    from collections import Counter
    import pandas as pd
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


def bundle_target_counts(bundle: Path) -> dict[str, int]:
    """Targets per category in the bundle's selection.csv."""
    out = {}
    path = bundle / "selection.csv"
    if path.exists():
        for line in path.read_text().splitlines()[1:]:
            if line.strip():
                cat = line.split(",")[0]
                out[cat] = out.get(cat, 0) + 1
    return out


def coverage(n_bundle, base_pred, cand_pred, category) -> dict:
    def targets(pred):
        return {t for t, _, _ in (pred or {}).get(category, set())}
    b, c = targets(base_pred), targets(cand_pred)
    return {"bundle": n_bundle if n_bundle is not None else "-", "base_predicted": len(b),
            "cand_predicted": len(c), "both_predicted": len(b & c)}


def failure_reasons(config_dir: Path) -> dict[str, str]:
    """
    {(category, TARGET): reason} for targets that still failed when run alone, read
    from the job logs (single job or shards, newest log wins): segfault, out of
    memory, time limit, featurization/runtime error, or unknown.
    """
    import re
    reasons = {}
    logs = list(config_dir.glob("job*.out")) + list(config_dir.glob("shards/*/job*.out"))
    for log in sorted(logs, key=lambda f: f.stat().st_mtime):      # newest last, so it wins
        try:
            text = log.read_text(errors="ignore")
        except OSError:
            continue
        for m in re.finditer(r"^--- ([^:\n]+): (\S+) alone ---$(.*?)(?=^--- |^=== |\Z)", text, re.M | re.S):
            cat, name, chunk = m.group(1).strip(), m.group(2).upper(), m.group(3)
            if re.search(r"Segmentation fault|SIGSEGV", chunk):
                why = "segfault"
            elif re.search(r"out[- ]of[- ]memory|oom[_-]?kill|\bKilled\b|OutOfMemoryError", chunk, re.I):
                why = "out of memory"
            elif re.search(r"DUE TO TIME LIMIT|CANCELLED AT", chunk):
                why = "time limit"
            elif re.search(r"Traceback|error", chunk, re.I):
                last = [ln for ln in chunk.splitlines() if re.search(r"Error|Exception", ln)]
                why = "error: " + (last[-1].strip()[:80] if last else "see log")
            else:
                why = "unknown"
            reasons[(cat, name)] = why
    return reasons


def check_calibration(calib: dict, path, categories) -> None:
    """A calibration file must cover every category being compared (no silent defaults)."""
    if not path:
        return
    missing = sorted(c for c in categories if c not in calib)
    if missing:
        raise SystemExit(f"[calibration] {path} has no entry for: {', '.join(missing)}. "
                         "Use a calibration file made for this benchmark set, or run without --calibration.")


def load_reference_tables(ref_dir: Path, categories) -> dict:
    tables = {}
    for cat in categories:
        hits = sorted((ref_dir / cat).glob("inference/*/collated.csv"))
        if hits:
            tables[cat] = load_collated(hits[0], cat)
    return tables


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


def category_outcome(rows, primary, missing, succ, paired=None, reliability=None) -> tuple[str, str]:
    """(outcome, reason) for one category; see PASSING_OUTCOMES above."""
    outcome, reason = _accuracy_outcome(rows, primary, missing, succ, paired)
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


def _accuracy_outcome(rows, primary, missing, succ, paired=None) -> tuple[str, str]:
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
    if paired["n_targets"] < MIN_TARGETS:
        return "INCONCLUSIVE", (f"only {paired['n_targets']} target(s) compared (minimum {MIN_TARGETS}); "
                                f"screen only: " + "; ".join(notes))
    if paired["paired_verdict"] == "IMPROVED":
        return "IMPROVED", "; ".join(notes)
    if p["w1_changed"]:
        notes.insert(1, f"distribution changed (W1 ratio {p['ratio']:.2f} > {p['threshold']:g})")
        return "CHANGED, WITHIN MARGIN", "; ".join(notes)
    return "NO DETECTABLE CHANGE", "; ".join(notes)


def category_verdict(rows, primary, missing, succ, paired=None, reliability=None) -> str:
    return category_outcome(rows, primary, missing, succ, paired, reliability)[0]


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


def report(out_dir: Path, comparisons: list, threshold: float) -> bool:
    import pandas as pd
    lines = ["# OpenFold3 statistical accuracy comparison", ""]
    all_rows, all_units, all_succ, all_paired, all_rel, overall = [], [], [], [], [], True
    for comp in comparisons:
        lines += [f"## {comp['candidate']} vs {comp['baseline']}", ""]
        summary_lines, w1_lines, outcomes = [], [], []
        missing_lines, succ_lines = [], []
        paired_lines, rel_lines, cov_lines, sig_loss = [], [], [], []
        for cat, (rows, units, primary, missing, succ, thr, paired, rel) in sorted(comp["results"].items()):
            tag = {"candidate": comp["candidate"], "baseline": comp["baseline"], "category": cat}
            all_rows += [{**tag, **r} for r in rows]
            all_units += [{**tag, **u} for u in units]
            all_succ += [{**tag, **x} for x in succ]
            if missing:
                missing_lines.append(f"| {cat} | {', '.join(missing)} |")
            for x in succ:
                succ_lines.append(f"| {cat} | {x['rule']} | {x['n_targets']} | {x['cand_rate']:.1%} | {x['base_rate']:.1%} | "
                                  f"{x['diff']:+.1%} [{x['lo']:+.1%}, {x['hi']:+.1%}] | -{x['margin']:.0%} | **{x['verdict']}** |")
            verdict, reason = category_outcome(rows, primary, missing, succ, paired, rel)
            outcomes.append(verdict)
            p0 = next((r for r in rows if r["metric"] == primary), None)
            not_pred = "-"
            if rel:
                reasons_all = rel.get("reasons") or {}
                all_rel.append({**tag, **{k: v for k, v in rel.items() if not isinstance(v, (list, dict))},
                                **{f"coverage_{k}": v for k, v in (rel.get("coverage") or {}).items()},
                                "lost_targets": " ".join(rel["lost_targets"]),
                                "lost_reasons": "; ".join(f"{t}:{reasons_all.get('candidate', {}).get((cat, t), 'unknown')}"
                                                          for t in rel["lost_targets"]),
                                "gained_targets": " ".join(rel["gained_targets"])})
                if rel["lost"]:
                    not_pred = f"{len(rel['lost_targets'])} targets ({rel['lost_fraction']:.1%} of structures)"
                cov = rel.get("coverage") or {}
                cov_lines.append(f"| {cat} | {cov.get('bundle', '-')} | {cov.get('base_predicted', '-')} | "
                                 f"{cov.get('cand_predicted', '-')} | {cov.get('both_predicted', '-')} | "
                                 f"{paired['n_targets'] if paired else 0} |")
                if rel["lost"] or rel["gained"]:
                    reasons = rel.get("reasons") or {}

                    def with_reason(names, side):
                        return " ".join(f"{t} ({reasons.get(side, {}).get((cat, t), 'unknown')})" for t in names) or "-"
                    rel_lines.append(f"| {cat} | {rel['base_structures']} | {rel['cand_structures']} | "
                                     f"{rel['lost']} | {with_reason(rel['lost_targets'], 'candidate')} | "
                                     f"{rel['gained']} | {with_reason(rel['gained_targets'], 'baseline')} |")
            summary_lines.append(
                f"| {cat} | **{verdict}** | {reason} | {primary} | "
                + (f"{p0['base_mean']:.3f} | {p0['cand_mean']:.3f} |" if p0 else "- | - |") + f" {not_pred} |")
            if paired:
                all_paired.append({**tag, **paired})
                if verdict in PASSING_OUTCOMES:
                    if paired.get("significant_loss"):
                        sig_loss.append(f"{cat} ({primary} {paired['effect']:+.3f})")
                    sig_loss += [f"{cat} ({x['lost']} structures not scored)" if x["rule"] == "structures scored"
                                 else f"{cat} ({x['rule']} {x['diff']:+.1%})" for x in succ if x.get("significant_loss")]
                paired_lines.append(
                    f"| {cat} | {primary} | {paired['n_targets']} | {paired['n_units']} | {paired['n_pairs']} | "
                    f"{paired['effect']:+.4f} [{paired['effect_lo']:+.4f}, {paired['effect_hi']:+.4f}] | "
                    f"-{paired['margin']:g} | **{paired['paired_verdict']}** | "
                    f"{paired['top1_effect']:+.4f} [{paired['top1_lo']:+.4f}, {paired['top1_hi']:+.4f}] | "
                    f"{paired['top1_verdict']} | {paired['ci_width_ratio']:.2f} | {paired['p_mean']:.3g} | {paired['p_w1']:.3g} |")
            p = p0
            if p is None:
                w1_lines.append(f"| {cat} | {primary} | 0 | - | - | - | - | - | {thr:g} | - |")
                continue
            w1_lines.append(f"| {cat} | {primary} | {p['n_units']} | {p['cand_mean']:.4f} | {p['base_mean']:.4f} | "
                            f"{p['mean_unit_wasserstein']:.4f} | {p['within_unit_std']:.4f} | {p['ratio']:.3f} | "
                            f"{thr:g} | {'yes' if p['w1_changed'] else 'no'} |")
        comp_outcome = overall_outcome(outcomes)
        comp_pass = comp_outcome == "PASS"
        counts = {o: outcomes.count(o) for o in dict.fromkeys(outcomes)}
        lines += [f"**Overall: {comp_outcome}** ("
                  + ", ".join(f"{o.lower()}: {n}" for o, n in counts.items()) + " categories)", ""]
        if sig_loss:
            lines += [f"Significant losses within the margin (passing, but the change is real): {', '.join(sig_loss)}.", ""]
        lines += ["| Category | Outcome | Reason | Primary metric | Baseline mean | Candidate mean | Not predicted by candidate |",
                  "|---|---|---|---|---|---|---|", *summary_lines, "",
                  "Outcomes: NO DETECTABLE CHANGE = accuracy non-inferior and no distribution change beyond the "
                  "threshold (not the same as identical); CHANGED, WITHIN MARGIN = predictions changed but accuracy "
                  "is non-inferior; IMPROVED = better beyond the margin; INCONCLUSIVE = non-inferiority not shown "
                  f"(interval reaches beyond the margin, fewer than {MIN_TARGETS} targets, or nothing to compare); "
                  f"INCOMPLETE = the candidate could not predict more than {MAX_UNPREDICTED_FRACTION:.0%} of the "
                  "structures the baseline predicted; WORSE = the mean change or a success rate dropped beyond "
                  "its margin, or results are missing. Accuracy is compared on structures both configs predicted. "
                  "Overall: FAIL if any category is WORSE, then INCOMPLETE, then INCONCLUSIVE, otherwise PASS.", "",
                  *(["Coverage (targets per category):", "",
                     "| Category | In bundle | Predicted by baseline | Predicted by candidate | Predicted by both | Compared |",
                     "|---|---|---|---|---|---|", *cov_lines, ""] if cov_lines else []),
                  *(["Prediction failures: structures one config predicted and the other could not, with the "
                     "failure reason from the job logs where found. Left out of the accuracy comparison.", "",
                     "| Category | Baseline structures | Candidate structures | Not predicted by candidate | Targets (reason) | Not predicted by baseline | Targets (reason) |",
                     "|---|---|---|---|---|---|---|", *rel_lines, ""] if rel_lines else []),
                  "Distribution check (Wasserstein): did the predictions change beyond the threshold? Labels the "
                  "outcome; does not decide pass or fail.", "",
                  "| Category | Primary metric | Units | Candidate mean | Baseline mean | Mean Wasserstein (W1) | Baseline spread | Ratio | Threshold | Changed |",
                  "|---|---|---|---|---|---|---|---|---|---|", *w1_lines]
        if paired_lines:
            lines += ["", "Paired analysis (seed s of the candidate vs seed s of the baseline). Change = candidate - "
                      "baseline, averaged over samples per seed, then over seeds and units; 95% interval from a "
                      "bootstrap over targets (interfaces of one target together), t-scaled for few targets. Verdict: WORSE if "
                      "the whole interval is below -margin, or the estimate is below -margin and the interval "
                      "excludes 0; PASS if the lower bound is at or above -margin; otherwise INCONCLUSIVE. Top-1 = "
                      "the same analysis on the top-ranked sample per seed, same rule (reported, does not gate); "
                      "width ratio = top-1 interval width / mean interval width. p (sign-flip) flips whole targets; "
                      "p (W1) tests the Wasserstein distance. Both p-values are informational.", "",
                      "| Category | Metric | Targets | Units | Pairs | Change [95% CI] | Margin | Verdict | Top-1 change [95% CI] | Top-1 verdict | Width ratio | p (sign-flip) | p (W1) |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|", *paired_lines]
        if succ_lines:
            lines += ["", "Success rates, judged with the same interval and rule as the mean change; structures "
                      "the candidate could not score count as unsuccessful. 'structures scored' = net share of the "
                      "baseline's scored structures that the candidate also scored (a count: WORSE if the net loss is "
                      f"above {MAX_UNSCORED_FRACTION:.0%}; the interval is for information):", "",
                      "| Category | Rule | Targets | Candidate | Baseline | Change [95% CI] | Margin | Verdict |",
                      "|---|---|---|---|---|---|---|---|", *succ_lines]
        flagged = [u for u in all_units if u["candidate"] == comp["candidate"] and u["baseline"] == comp["baseline"]
                   and u["flagged"] and u["metric"] == CATEGORY_METRICS[u["category"]][0]]
        if flagged:
            lines += ["", "Flagged units (primary metric, ratio above the category threshold):", "",
                      "| Category | Unit | Candidate mean | Baseline mean | Wasserstein (W1) | Ratio |", "|---|---|---|---|---|---|"]
            for u in sorted(flagged, key=lambda x: -x["ratio"]):
                lines.append(f"| {u['category']} | {u['unit']} | {u['cand_mean']:.4f} | {u['base_mean']:.4f} | {u['wasserstein']:.4f} | {u['ratio']:.2f} |")
        if missing_lines:
            lines += ["", "Scored in the baseline but not in the candidate (the candidate produced no "
                      "scorable result, e.g. the scorer could not match the ligand or interface):", "",
                      "| Category | Missing units |", "|---|---|", *missing_lines]
        lines += [""]
        overall &= comp_pass if comp.get("gating", True) else True

    lines += ["## Method", "",
              "For each category, the primary metric is compared unit by unit (a target, or a target "
              "interface/ligand for interface metrics), on the structures both configs predicted. Paired "
              "change (decides): seed s of the candidate vs seed s of the baseline, averaged over samples, "
              "with a 95% bootstrap interval over targets (interfaces of a target together; t-scaled for few "
              "targets), against a fixed one-sided non-inferiority margin. Success rates use the same "
              "interval and rule. Structures one config could score and the other could not are counted; a "
              f"net loss above {MAX_UNSCORED_FRACTION:.0%} of the baseline's is WORSE. Fewer than "
              f"{MIN_TARGETS} compared targets cannot pass. Distribution check (labels only): "
              "per unit, the Wasserstein distance between the candidate's and baseline's scores over seeds "
              "x samples; the mean over units divided by the baseline's mean within-unit standard deviation "
              "(floored at 0.01, or 0.1 A for RMSD-type metrics), compared with a fixed threshold "
              f"(default {threshold}, or from the calibration file). Comparisons against published reference "
              "results are informational and do not gate the overall verdict.", ""]
    (out_dir / "report.md").write_text("\n".join(lines))
    pd.DataFrame(all_rows).to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(all_units).to_csv(out_dir / "by_unit.csv", index=False)
    pd.DataFrame(all_succ).to_csv(out_dir / "success.csv", index=False)
    pd.DataFrame(all_paired).to_csv(out_dir / "paired.csv", index=False)
    pd.DataFrame(all_rel).to_csv(out_dir / "reliability.csv", index=False)
    print("\n".join(lines))
    return overall


# With many targets, per-target plots show only the units that moved most (largest W1).
PLOT_MAX_UNITS = 40

PLOT_BASELINE = "#257de0"   # categorical slot 1 (blue)
PLOT_CANDIDATE = "#f47230"  # categorical slot 2 (orange)
PLOT_TEXT, PLOT_TEXT2, PLOT_GRID = "#191919", "#666666", "#e6e6e6"


def make_plots(out_dir: Path, base_name: str, tables: dict, comparisons: list, threshold: float) -> None:
    """
    plots/overview.png - per candidate, the category ratios vs the threshold.
    plots/<candidate>_vs_<baseline>.pdf - per category, every unit's score
        distribution (all seeds x samples) for baseline and candidate side by side.
    """
    import math
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    plt.rcParams.update({
        "font.size": 9, "text.color": PLOT_TEXT, "axes.labelcolor": PLOT_TEXT2,
        "xtick.color": PLOT_TEXT2, "ytick.color": PLOT_TEXT2, "axes.edgecolor": PLOT_GRID,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
        "axes.titleweight": "bold", "figure.dpi": 150,
    })
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    comps = [c for c in comparisons if c.get("gating", True)]
    if not comps:
        return
    cats = sorted({cat for c in comps for cat in c["results"]})

    # 1. Overview: one panel per candidate, category ratio on a log-like axis.
    fig, axes = plt.subplots(1, len(comps), figsize=(3.6 * len(comps) + 1.6, 0.42 * len(cats) + 1.4),
                             sharey=True, squeeze=False)
    cap = 1000.0
    for ax, comp in zip(axes[0], comps):
        for y, cat in enumerate(cats):
            rows, _, primary, missing, succ, thr, paired, rel = comp["results"].get(cat, ([], [], None, [], [], threshold, None, None))
            p = next((r for r in rows if r["metric"] == primary), None)
            ax.plot([thr, thr], [y - 0.3, y + 0.3], color=PLOT_TEXT2, linestyle=(0, (2, 2)), linewidth=1)
            if p is None and not missing:
                ax.text(0.02, y, "no data", va="center", color=PLOT_TEXT2, fontsize=8)
                continue
            ratio = p["ratio"] if p else math.inf
            x = min(ratio, cap) if not math.isnan(ratio) else 0.0
            cat_verdict = category_verdict(rows, primary, missing, succ, paired, rel)
            failed = cat_verdict not in PASSING_OUTCOMES
            ax.scatter([x], [y], s=40, color=PLOT_BASELINE, edgecolor="white", linewidth=0.8, zorder=3)
            note = "∞" if ratio >= cap else f"{ratio:.2f}"
            if missing and p is None:
                note = "no result"
            ax.text(x, y + 0.32, note, ha="center", fontsize=7, color=PLOT_TEXT2)
            if failed:
                ax.text(1.02, y, cat_verdict, transform=ax.get_yaxis_transform(), va="center",
                        fontsize=8, fontweight="bold", color=PLOT_TEXT)
        ax.text(0.0, len(cats) - 0.35, "dashes: category threshold", fontsize=7, color=PLOT_TEXT2)
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlim(-0.01, cap * 1.5)
        ax.set_title(f"{comp['candidate']} vs {comp['baseline']}", loc="left")
        ax.set_xlabel("Wasserstein (W1) / within-target spread")
        ax.grid(axis="x", color=PLOT_GRID, linewidth=0.6)
        ax.set_ylim(-0.6, len(cats) - 0.2)
    axes[0][0].set_yticks(range(len(cats)), [c.replace("_", " ") for c in cats])
    fig.suptitle("Distribution shift by category; right: category outcome (also uses paired change, success rates, missing results)",
                 x=0.01, ha="left", fontsize=10, color=PLOT_TEXT)
    fig.tight_layout()
    fig.savefig(plot_dir / "overview.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Per comparison: one page per category with every unit's distribution.
    rng = np.random.default_rng(0)
    for comp in comps:
        cand_name = comp["candidate"]
        with PdfPages(plot_dir / f"{cand_name}_vs_{base_name}.pdf") as pdf:
            for cat in cats:
                if cat not in tables[base_name]:
                    continue
                base_df, primary, _ = tables[base_name][cat]
                cand_df = tables.get(cand_name, {}).get(cat, (None,))[0]
                units = sorted(set(base_df["unit"]) | (set(cand_df["unit"]) if cand_df is not None else set()))
                if not units:
                    continue
                _r = comp["results"].get(cat)
                moved_note = ""
                if len(units) > PLOT_MAX_UNITS and _r:
                    w1 = {r["unit"]: r["wasserstein"] for r in _r[1] if r["metric"] == primary}
                    units = sorted(sorted(units, key=lambda u: -w1.get(u, float("inf")))[:PLOT_MAX_UNITS])
                    moved_note = f" ({PLOT_MAX_UNITS} of {len(w1)} units that moved most)"
                fig, ax = plt.subplots(figsize=(max(4.5, 0.85 * len(units) + 2.2), 3.6))
                for i, u in enumerate(units):
                    for offset, df, color in ((-0.18, base_df, PLOT_BASELINE), (0.18, cand_df, PLOT_CANDIDATE)):
                        vals = df.loc[df["unit"] == u, primary].dropna().to_numpy() if df is not None else np.array([])
                        if len(vals) == 0:
                            ax.text(i + offset, 0.02, "none", rotation=90, ha="center", va="bottom",
                                    fontsize=7, color=PLOT_TEXT2, transform=ax.get_xaxis_transform())
                            continue
                        xs = i + offset + rng.uniform(-0.07, 0.07, len(vals))
                        ax.scatter(xs, vals, s=14, color=color, alpha=0.75, edgecolor="white", linewidth=0.5, zorder=3)
                        ax.hlines(np.median(vals), i + offset - 0.12, i + offset + 0.12, color=PLOT_TEXT, linewidth=1.5, zorder=4)
                rows, unit_rows, _, missing, succ, thr, paired, rel = comp["results"].get(cat, ([], [], primary, [], [], threshold, None, None))
                # Per-unit Wasserstein distance and ratio above each pair of columns.
                per_unit = {r["unit"]: r for r in unit_rows if r["metric"] == primary}
                lo, hi = ax.get_ylim()
                ax.set_ylim(lo, hi + 0.22 * (hi - lo))
                for i, u in enumerate(units):
                    r = per_unit.get(u)
                    if r is None:
                        continue
                    ax.text(i, 0.985, f"W1 {r['wasserstein']:.3g}\nratio {r['ratio']:.2g}",
                            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7,
                            color=PLOT_TEXT if r["flagged"] else PLOT_TEXT2,
                            fontweight="bold" if r["flagged"] else "normal")
                p = next((r for r in rows if r["metric"] == primary), None)
                verdict = category_verdict(rows, primary, missing, succ, paired, rel)
                detail = (f"mean W1 {p['mean_unit_wasserstein']:.3g} / baseline spread "
                          f"{p['within_unit_std']:.3g} = ratio {p['ratio']:.3g} (threshold {thr:g})") if p else ""
                if missing:
                    detail += (", " if detail else "") + f"missing in candidate: {', '.join(missing)}"
                ax.set_title(f"{cat.replace('_', ' ')}: {primary}{moved_note}", loc="left", pad=16)
                ax.text(0, 1.015, f"{verdict}  {detail}", transform=ax.transAxes, fontsize=8,
                        color=PLOT_TEXT2, va="bottom")
                ax.set_xticks(range(len(units)), units, rotation=30 if len(units) > 4 else 0, ha="right" if len(units) > 4 else "center")
                ax.set_ylabel(primary)
                ax.grid(axis="y", color=PLOT_GRID, linewidth=0.6)
                ax.scatter([], [], s=24, color=PLOT_BASELINE, label=f"{base_name} (baseline)")
                ax.scatter([], [], s=24, color=PLOT_CANDIDATE, label=cand_name)
                ax.plot([], [], color=PLOT_TEXT, linewidth=1.5, label="median")
                ax.plot([], [], linestyle="none", label="top labels: per-target\nWasserstein (W1) and ratio;\nbold = above threshold")
                ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
                fig.tight_layout()
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
    print(f"[plots] wrote {plot_dir}")


def make_pairplots(out_dir: Path, base_name: str, tables: dict, comparisons: list) -> None:
    """
    plots/pairplots_<candidate>_vs_<baseline>.pdf - seaborn pairplots of all
    available metrics, baseline vs candidate: one page per category (all targets
    pooled), then one page per target/interface.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
    from matplotlib.backends.backend_pdf import PdfPages

    sns.set_theme(context="notebook", style="ticks")
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    def one_page(df, metrics, labels, title, pdf):
        palette = {labels[0]: PLOT_BASELINE, labels[1]: PLOT_CANDIDATE}
        # Drop metrics that are entirely missing or constant (nothing to plot).
        cols = [m for m in metrics if df[m].notna().any() and df[m].nunique() > 1]
        if not cols:
            return
        df = df.dropna(subset=cols)
        if df.empty:
            return
        kw = dict(vars=cols, hue="config", hue_order=[l for l in labels if l in set(df["config"])],
                  palette=palette, plot_kws={"alpha": 0.5, "s": 20, "edgecolor": "none"})
        try:
            g = sns.pairplot(df, diag_kind="kde", diag_kws={"fill": True, "alpha": 0.4, "warn_singular": False}, **kw)
        except Exception:
            g = sns.pairplot(df, diag_kind="hist", **kw)
        g.fig.suptitle(title, y=1.02)
        pdf.savefig(g.fig, bbox_inches="tight")
        plt.close(g.fig)

    for comp in [c for c in comparisons if c.get("gating", True)]:
        cand_name = comp["candidate"]
        labels = [f"{base_name} (baseline)", cand_name]
        with PdfPages(plot_dir / f"pairplots_{cand_name}_vs_{base_name}.pdf") as pdf:
            for cat in sorted(tables[base_name]):
                base_df, primary, metrics = tables[base_name][cat]
                cand_df = tables.get(cand_name, {}).get(cat, (None,))[0]
                extra = [m for m in PAIRPLOT_METRICS.get(CATEGORY_SCORER.get(cat), []) if m in base_df.columns]
                cols = list(dict.fromkeys([*metrics, *extra]))
                parts = [base_df.assign(config=labels[0])]
                if cand_df is not None:
                    parts.append(cand_df.assign(config=labels[1]))
                df = pd.concat(parts, ignore_index=True)
                cols = [c for c in cols if c in df.columns]
                one_page(df, cols, labels, f"{cat.replace('_', ' ')} - all targets: {labels[1]} vs {labels[0]}", pdf)
                unit_list = sorted(df["unit"].unique())
                _r = comp["results"].get(cat)
                if len(unit_list) > PLOT_MAX_UNITS and _r:
                    w1 = {r["unit"]: r["wasserstein"] for r in _r[1] if r["metric"] == primary}
                    unit_list = sorted(unit_list, key=lambda u: -w1.get(u, float("inf")))[:PLOT_MAX_UNITS]
                for unit in unit_list:
                    one_page(df[df["unit"] == unit], cols, labels,
                             f"{cat.replace('_', ' ')} - {unit}: {labels[1]} vs {labels[0]}", pdf)
    print(f"[plots] wrote pairplots to {plot_dir}")


def analyze(args) -> bool:
    out_dir = Path(args.out_dir)
    cfgs = [yaml.safe_load(Path(a).read_text()) for a in args.configs]
    allowed = bundle_interfaces(Path(args.bundle))
    tables = {a["name"]: restrict_to_interfaces(load_config_tables(out_dir / "configs" / a["name"]), allowed)
              for a in cfgs}
    predicted = {a["name"]: load_predicted(out_dir / "configs" / a["name"]) for a in cfgs}
    reasons = {a["name"]: failure_reasons(out_dir / "configs" / a["name"]) for a in cfgs}
    in_bundle = bundle_target_counts(Path(args.bundle))
    calib = load_calibration(getattr(args, "calibration", None))
    check_calibration(calib, getattr(args, "calibration", None),
                      set(tables[cfgs[0]["name"]]) | {c for c in in_bundle if c in CATEGORY_METRICS})

    def thresholds(cat):
        c = calib.get(cat, {})
        return c.get("ratio_threshold", args.threshold), c.get("success_margin", args.success_margin)

    def equivalence_margin(cat, primary):
        return calib.get(cat, {}).get("equivalence_margin",
                                      EQUIVALENCE_MARGIN.get(primary, EQUIVALENCE_MARGIN_DEFAULT))

    comparisons = []
    base_name = cfgs[0]["name"]
    for cfg in cfgs[1:]:
        res = {}
        expected = sorted((set(tables[base_name]) | set(tables[cfg["name"]])
                           | {c for c in in_bundle if c in CATEGORY_METRICS}))
        for cat in expected:
            thr, margin = thresholds(cat)
            if cat not in tables[base_name]:
                # Expected (in the bundle or scored for the candidate) but no baseline results.
                res[cat] = ([], [], CATEGORY_METRICS[cat][0], [], [], thr, None,
                            {"lost": 0, "gained": 0, "lost_targets": [], "gained_targets": [], "lost_fraction": 0.0,
                             "base_structures": 0, "cand_structures": 0, "lost_detail": "",
                             "coverage": coverage(in_bundle.get(cat), predicted[base_name], predicted[cfg["name"]], cat)})
                continue
            base_full, primary, metrics = tables[base_name][cat]
            cand = tables[cfg["name"]].get(cat, (None,))[0]
            base_df, cand, rel = align_predicted(base_full, cand, predicted[base_name], predicted[cfg["name"]], cat)
            if rel is not None:
                rel["coverage"] = coverage(in_bundle.get(cat), predicted[base_name], predicted[cfg["name"]], cat)
                rel["reasons"] = {"candidate": reasons[cfg["name"]], "baseline": reasons[base_name]}
            if cand is not None and len(cand):
                rows, units, missing = compare(cand, base_df, metrics, thr)
            else:
                # The candidate produced no results at all for this category.
                rows, units = [], []
                missing = sorted(set(base_df.loc[base_df[primary].notna(), "unit"])) if primary in base_df else []
            paired = (paired_tests(cand, base_df, primary, equivalence_margin(cat, primary))
                      if cand is not None and len(cand) else None)
            res[cat] = (rows, units, primary, missing, success_rates(cand, base_df, cat, margin), thr, paired, rel)
        comparisons.append({"candidate": cfg["name"], "baseline": base_name, "results": res, "gating": True})
    if args.reference_collated:
        ref = restrict_to_interfaces(load_reference_tables(Path(args.reference_collated),
                                     {c for t in tables.values() for c in t}), allowed)
        label = args.reference_label or Path(args.reference_collated).name
        for cfg in cfgs:
            res = {}
            for cat, (cand, primary, metrics) in tables[cfg["name"]].items():
                if cat in ref:
                    thr, margin = thresholds(cat)
                    rows, units, missing = compare(cand, ref[cat][0], metrics, thr)
                    keys = lambda df: set(zip(df["target"], df["seed"], df["sample"]))
                    succ = success_rates(cand, ref[cat][0], cat, margin) if keys(cand) & keys(ref[cat][0]) else []
                    res[cat] = (rows, units, primary, missing, succ, thr, None, None)
            comparisons.append({"candidate": cfg["name"], "baseline": f"{label} (published)",
                                "results": res, "gating": False})
    overall = report(out_dir, comparisons, args.threshold)
    try:
        make_plots(out_dir, base_name, tables, comparisons, args.threshold)
        make_pairplots(out_dir, base_name, tables, comparisons)
    except Exception as e:  # plots are a convenience; never block the verdict
        print(f"[plots] WARNING: plotting failed: {e}")
    return overall


def calibrate(args) -> int:
    """
    Derive per-category thresholds from comparisons of changes known not to affect
    accuracy (e.g. a kernel toggle or a precision variant), run with the same seeds
    as the baseline: a change may move results by at most `factor` times the
    largest shift those harmless changes caused.
    """
    import pandas as pd
    out_dir = Path(args.out_dir)
    summary = pd.read_csv(out_dir / "summary.csv")
    summary = summary[~summary["baseline"].astype(str).str.endswith("(published)")]
    wanted = [c.strip() for c in (args.candidates or "").split(",") if c.strip()]
    if wanted:
        unknown = sorted(set(wanted) - set(summary["candidate"]))
        if unknown:
            raise SystemExit(f"[calibrate] candidates not found in {out_dir}/summary.csv: {unknown}")
        summary = summary[summary["candidate"].isin(wanted)]
    succ_path = out_dir / "success.csv"
    succ = pd.read_csv(succ_path) if succ_path.exists() and succ_path.stat().st_size > 1 else pd.DataFrame()
    if not succ.empty:
        succ = succ[~succ["baseline"].astype(str).str.endswith("(published)")]
        if wanted:
            succ = succ[succ["candidate"].isin(wanted)]

    cats = {}
    for cat, (primary, _) in sorted(CATEGORY_METRICS.items()):
        rows = summary[(summary["category"] == cat) & (summary["metric"] == primary)]
        if rows.empty:
            continue
        observed = float(rows["ratio"].max())
        entry = {"observed_ratio": round(observed, 4),
                 "ratio_threshold": round(max(args.factor * observed, args.min_threshold), 4),
                 "equivalence_margin": EQUIVALENCE_MARGIN.get(primary, EQUIVALENCE_MARGIN_DEFAULT)}
        if observed == 0:
            print(f"[calibrate] note: {cat}: no shift at all in the reference comparisons; using the minimum threshold")
        if not succ.empty:
            s_rows = succ[(succ["category"] == cat) & (succ["rule"] != "structures scored")]
            if not s_rows.empty:
                change = float(s_rows["diff"].abs().max())
                entry["observed_success_change"] = round(change, 4)
                entry["success_margin"] = round(max(args.factor * change, args.min_margin), 4)
        cats[cat] = entry

    out = Path(args.output) if args.output else out_dir / "calibration.yml"
    out.write_text(yaml.safe_dump({
        "source": out_dir.name, "created": time.strftime("%Y-%m-%d"), "factor": args.factor,
        "candidates": wanted or sorted(set(summary["candidate"])),
        "note": "ratio_threshold and success_margin = factor x the largest shift caused by the listed harmless "
                "changes (same seeds as the baseline), with minimums. equivalence_margin = the largest change in "
                "the primary metric that counts as no change; fixed in advance, not derived from data. "
                "Do not edit after looking at a candidate's results.",
        "categories": cats,
    }, sort_keys=False))
    print(yaml.safe_dump(cats, sort_keys=False))
    print(f"[calibrate] wrote {out}")
    return 0


def finished_targets(pred_dir: Path, expected: int) -> set[str]:
    """Targets with all `expected` structures (seeds x samples) written."""
    done = set()
    if pred_dir.exists():
        for q in pred_dir.iterdir():
            if q.is_dir() and sum(1 for _ in q.glob("seed_*/*_model.cif")) >= expected:
                done.add(q.name)
    return done


def pending(args) -> int:
    """
    (internal) Targets of a query file that are not finished yet. Writes them as a
    query file (--out), or prints their names (--list). Exit code 3 if none.
    """
    q = json.loads(Path(args.query_json).read_text())
    done = finished_targets(Path(args.pred_dir), args.expected)
    names = [n for n in q["queries"] if n not in done]
    if args.only:
        names = [n for n in names if n == args.only]
    if not names:
        return 3
    if args.list:
        print("\n".join(names))
    if args.out:
        Path(args.out).write_text(json.dumps({**q, "queries": {n: q["queries"][n] for n in names}}, indent=1))
    return 0


# ---------------------------------------------------------------------------
# Sensitivity: how well each statistic separates known-bad from harmless changes
# ---------------------------------------------------------------------------

METHODS = [
    ("w1_ratio", "W1 ratio > threshold"),
    ("w1_perm", "W1 permutation p < 0.05"),
    ("paired", "Mean change WORSE"),
    ("top1", "Top-ranked sample WORSE (same rule)"),
    ("worse", "Outcome WORSE"),
    ("not_pass", "Outcome not PASS"),
]


def sensitivity(args) -> int:
    """
    For every candidate in a run (harmless changes and known-bad changes alike),
    compute each statistic on all seeds and on every subset of `--subset-size`
    seeds, and record how often it flags the category. Known-bad changes should be
    flagged; harmless changes should not.
    """
    import itertools
    import numpy as np
    import pandas as pd
    out_dir = Path(args.out_dir)
    allowed = bundle_interfaces(Path(args.bundle))
    calib = load_calibration(args.calibration)
    harmless = [x.strip() for x in args.harmless.split(",") if x.strip()]
    damaged = [x.strip() for x in args.damaged.split(",") if x.strip()]
    names = [args.baseline, *harmless, *damaged]
    tables = {n: restrict_to_interfaces(load_config_tables(out_dir / "configs" / n), allowed) for n in names}
    predicted = {n: load_predicted(out_dir / "configs" / n) for n in names}
    base_tables = tables[args.baseline]
    check_calibration(calib, args.calibration, base_tables)
    seeds_all = sorted({int(x) for df, _, _ in base_tables.values() for x in df["seed"].unique()})
    subsets = [None] + [list(c) for c in itertools.combinations(seeds_all, args.subset_size)]

    recs = []
    for cand_name in harmless + damaged:
        kind = "harmless" if cand_name in harmless else "known-bad"
        for cat, (base_full, primary, metrics) in sorted(base_tables.items()):
            c = calib.get(cat, {})
            thr = c.get("ratio_threshold", args.threshold)
            smargin = c.get("success_margin", args.success_margin)
            emargin = c.get("equivalence_margin", EQUIVALENCE_MARGIN.get(primary, EQUIVALENCE_MARGIN_DEFAULT))
            base_df, cand_df, rel = align_predicted(base_full, tables[cand_name].get(cat, (None,))[0],
                                                    predicted[args.baseline], predicted[cand_name], cat)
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
                succ = success_rates(cdf, b, cat, smargin)
                if sub is None and paired:
                    shift = paired["effect"]   # paired change on all seeds
                p = next((r for r in rows if r["metric"] == primary), None)
                outcome = category_verdict(rows, primary, missing, succ, paired, rel)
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
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 9, "text.color": PLOT_TEXT, "axes.labelcolor": PLOT_TEXT2,
                             "xtick.color": PLOT_TEXT2, "ytick.color": PLOT_TEXT2, "axes.edgecolor": PLOT_GRID,
                             "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
        fig, axes = plt.subplots(1, len(METHODS), figsize=(3.0 * len(METHODS), 3.2), sharey=True)
        x = df_k["size"].abs().clip(lower=0.01, upper=100)
        for ax, (k, lbl) in zip(axes, METHODS):
            for kind, color in (("harmless", PLOT_CANDIDATE), ("known-bad", PLOT_BASELINE)):
                m = (df_k["kind"] == kind) & ((df_k["size"] >= 0) | (df_k["kind"] == "harmless"))
                ax.scatter(x[m], df_k.loc[m, f"flag_{k}"], s=22, color=color, alpha=0.8,
                           edgecolor="white", linewidth=0.6, label=kind, zorder=3)
            ax.axvline(1.0, color=PLOT_TEXT2, linestyle=(0, (2, 2)), linewidth=1)
            ax.set_xscale("log")
            ax.set_title(lbl, fontsize=9, loc="left")
            ax.set_xlabel("loss / margin (gains not shown)")
            ax.grid(color=PLOT_GRID, linewidth=0.6)
        axes[0].set_ylabel(f"flagged (fraction of {args.subset_size}-seed subsets)")
        axes[-1].legend(loc="lower right", frameon=False, fontsize=8)
        fig.suptitle("Detection vs size of the change (each point = one candidate x category; dashes = margin)",
                     x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        (out_dir / "plots").mkdir(exist_ok=True)
        fig.savefig(out_dir / "plots" / "sensitivity.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"[plots] WARNING: sensitivity plot failed: {e}")
    print(f"[sensitivity] wrote {out_dir}/sensitivity.md, sensitivity.csv, sensitivity_detail.csv")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--bundle", required=True, type=Path)
        p.add_argument("--bench-repo", type=Path, default=Path(__file__).resolve().parent.parent,
                       help="openfold-3-benchmarking checkout (default: the one containing this script)")
        p.add_argument("--conda-sh", required=True)
        p.add_argument("--ost-env", default="main")
        p.add_argument("--of3-env", default="of3_internal")
        p.add_argument("--workers", type=int, default=20)

    r = sub.add_parser("run", help="Resolve bundle, run every config, score, compare.")
    common(r)
    r.add_argument("--baseline", required=True, help="Config YAML for the baseline (the reference code).")
    r.add_argument("--candidate", action="append", required=True,
                   help="Config YAML for a candidate (the code with your change); repeat to compare several.")
    r.add_argument("--out-dir", required=True, type=Path)
    r.add_argument("--targets", default="all", help="'all', or comma-separated query names and/or categories.")
    r.add_argument("--per-category", type=int, default=None,
                   help="Keep a reproducible random subset of at most N targets per category.")
    r.add_argument("--sample-seed", type=int, default=0, help="Seed for --per-category sampling.")
    r.add_argument("--shards", type=int, default=1,
                   help="Split each config's targets into N jobs (one GPU each); results are collated at the end.")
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
                   help="Do not re-run configs that already have scored results in --out-dir "
                        "(e.g. to add candidates to an earlier run against the same baseline).")
    r.add_argument("--strict", action="store_true", help="Exit 1 if the overall verdict is FAIL.")

    c = sub.add_parser("calibrate", help="Derive per-category thresholds from runs of harmless changes.")
    c.add_argument("--out-dir", required=True, type=Path,
                   help="Run directory whose candidates are changes known not to affect accuracy.")
    c.add_argument("--candidates", default=None,
                   help="Comma-separated candidate names to use (default: all candidates in the run).")
    c.add_argument("--factor", type=float, default=2.0)
    c.add_argument("--min-threshold", type=float, default=0.25)
    c.add_argument("--min-margin", type=float, default=0.05)
    c.add_argument("--output", default=None, help="Default: <out-dir>/calibration.yml")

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

    pq = sub.add_parser("pending", help="(internal) list or write a config's unfinished targets.")
    pq.add_argument("--query-json", required=True)
    pq.add_argument("--pred-dir", required=True)
    pq.add_argument("--expected", type=int, required=True, help="Structures per finished target (seeds x samples).")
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

    args = ap.parse_args()
    if args.cmd == "run":
        args.configs = [args.baseline, *args.candidate]  # baseline first; used throughout

    if args.cmd == "score":
        return score_config(args)
    if args.cmd == "calibrate":
        return calibrate(args)
    if args.cmd == "sensitivity":
        return sensitivity(args)
    if args.cmd == "pending":
        return pending(args)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.bundle = args.bundle.resolve()
    args.bench_repo = args.bench_repo.resolve()
    args.seed_list = [int(x) for x in args.seeds.split(",") if x.strip()]

    if not args.analyze_only:
        cfgs = [yaml.safe_load(Path(a).read_text()) for a in args.configs]
        names = [a["name"] for a in cfgs]
        if len(set(names)) != len(names):
            raise SystemExit("Config names must be unique.")
        preflight_check(args, cfgs)
        if args.reuse_existing:
            done = [a for a in cfgs if any((args.out_dir / "configs" / a["name"] / "collated").glob("*.csv"))
                    and not (args.out_dir / "configs" / a["name"] / "shards").exists()]
            for a in done:
                print(f"[run] reusing existing results for '{a['name']}' (configs/{a['name']}/collated)")
            cfgs = [a for a in cfgs if a not in done]
        for a in cfgs:
            prepare_checkout(a, args)
        resolved = resolve_bundle(args.bundle, args.targets, args.seed_list, args.out_dir,
                                  args.per_category, args.sample_seed)
        jobs = {}
        for a in cfgs:
            jobs.update(write_config_jobs(a, resolved, args, args.out_dir / "configs" / a["name"]))
        print(f"[run] {len(jobs)} job(s) for {len(cfgs)} config(s)", flush=True)
        results = run_jobs(jobs, args) if jobs else {}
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
            env = a.get("conda_env") or args.of3_env
            rc = run([sys.executable, str(Path(__file__).resolve()), "score", "--config-dir", str(config_dir),
                      "--phase", "collate", "--bundle", str(args.bundle), "--bench-repo", str(args.bench_repo),
                      "--conda-sh", args.conda_sh, "--ost-env", args.ost_env, "--of3-env", env,
                      "--workers", str(args.workers), "--name", a["name"]])
            if rc:
                print(f"[run] WARNING: collating '{a['name']}' returned {rc}")
        bad = {k: v for k, v in results.items() if v != 0}
        if bad:
            for name, rc in sorted(bad.items()):
                print(f"[run] FAILED: job '{name}' exited {rc}", flush=True)
                _print_job_log_tail(jobs[name])
            print(f"[run] WARNING: {len(bad)} job(s) failed; comparing whatever was scored.", flush=True)

    overall = analyze(args)
    return 1 if (args.strict and not overall) else 0


if __name__ == "__main__":
    sys.exit(main())
