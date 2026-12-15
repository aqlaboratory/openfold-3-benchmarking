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
Running OpenFold3 predictions (OpenFold3-specific): bundle resolution, checkouts,
job scripts (sharded, resumable per (target, seed)), local and Slurm launch,
`pending`, and reading failure reasons from the job logs.
"""

import copy
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import yaml

from accuracy_ab.categories import load_categories

# The command-line tool the job scripts call back into (score, pending).
TOOL = Path(__file__).resolve().parent.parent / "of3_accuracy_comparison.py"

# Merged over the bundle's runner YAML (a config's runner_overrides still win). Full
# per-atom confidences as compressed npz instead of JSON (uncompressed JSON was most of
# a run's disk use), in float32 since OF3's npz default is float16 (openfold-3#165).
# The aggregated confidences, which the tool reads, stay JSON.
RUNNER_DEFAULTS = {"output_writer_settings": {"full_confidence_output_format": "npz",
                                              "full_confidence_output_dtype": "float32"}}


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


def run(cmd: list[str], cwd: Path | None = None) -> int:
    print(f"[run] {' '.join(cmd) if len(' '.join(cmd)) < 400 else cmd[-1][:400]}", flush=True)
    return subprocess.run(cmd, cwd=cwd).returncode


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
                   per_category: int | None = None, sample_seed: int = 0,
                   category_names: set[str] | None = None,
                   order: list[tuple[str, str]] | None = None) -> dict:
    """
    Returns {category: path_to_query_json} for the selected targets, with all
    bundle paths rewritten to this machine, plus a resolved base runner dict.
    targets may name whole categories (category_names, default: those of the default
    category file). With per_category,
    keeps a reproducible random subset of at most that many targets per category
    (same subset for the same seed and bundle). order: instead of targets, the
    (category, target) pairs to run, in the order to run them (kept as "order").
    """
    if order is not None:
        if targets.strip().lower() != "all" or per_category:
            raise SystemExit("[bundle] a work order replaces --targets and --per-category")
        names = [q for _, q in order]
        if len(set(n.upper() for n in names)) != len(names):
            raise SystemExit("[bundle] the work order lists a target twice")
        targets = ",".join(names)
    bundle = bundle.resolve()
    category_names = set(load_categories()) if category_names is None else category_names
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
            if t in category_names:              # a whole category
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
    resolved = {"queries": query_paths, "runner": runner}
    if order is not None:
        resolved["order"] = _resolve_order(order, per_cat)
        (qdir / "order.csv").write_text(
            "category,query\n" + "".join(f"{c},{q}\n" for c, q in resolved["order"]))
    return resolved


def _resolve_order(order: list[tuple[str, str]], per_cat: dict[str, dict]) -> list[tuple[str, str]]:
    """The work order with the bundle's spelling of each name; its categories must be the bundle's."""
    found = {n.upper(): (cat, n) for cat, qs in per_cat.items() for n in qs}
    out = []
    for cat, q in order:
        if q.upper() not in found:
            raise SystemExit(f"[bundle] work order target {q} is not in the bundle")
        if found[q.upper()][0] != cat:
            raise SystemExit(f"[bundle] work order lists {q} under {cat}; the tool runs it under "
                             f"{found[q.upper()][0]} (a query in two categories runs in the last one)")
        out.append(found[q.upper()])
    return out


# ---------------------------------------------------------------------------
# Job per config: inference for every category, then scoring
# ---------------------------------------------------------------------------

def is_local_commit_id(repo: Path, ref: str) -> bool:
    """Whether ref is a (possibly abbreviated) commit ID of a commit present in repo."""
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", ref):
        return False
    r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                       capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip().startswith(ref.lower())


def git_worktree(repo: Path, ref: str, dest: Path) -> str:
    """Check out ref of repo as a detached worktree at dest; returns the commit."""
    # A ref other than a commit ID the clone already has (e.g. origin/<branch>) may
    # be stale, so a failed fetch is an error rather than a silent use of the old ref.
    if not is_local_commit_id(repo, ref):
        if subprocess.run(["git", "-C", str(repo), "fetch", "--quiet", "--all"]).returncode:
            raise SystemExit(f"'git fetch --all' failed in {repo}, so '{ref}' may be out of date. "
                             "Fix the remotes, or use a commit ID the clone already has.")
    if dest.exists():
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", "--detach", ref], check=True)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(repo), "worktree", "add", "--quiet", "--detach", str(dest), ref], check=True)
    return subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def prepare_checkout(cfg: dict, args) -> None:
    """
    For configs with git_ref: create a worktree of --of3-repo at that ref. Same for
    each extra_checkouts entry with repo and git_ref (instead of an existing path).
    """
    ref = cfg.get("git_ref")
    if ref:
        if cfg.get("pythonpath"):
            raise SystemExit(f"Config '{cfg['name']}': use either git_ref or pythonpath, not both.")
        if not args.of3_repo:
            raise SystemExit(f"Config '{cfg['name']}' has git_ref; pass --of3-repo (an OpenFold3 git clone).")
        dest = (args.out_dir / "checkouts" / cfg["name"]).resolve()
        commit = git_worktree(Path(args.of3_repo).resolve(), ref, dest)
        cfg["pythonpath"] = str(dest)
        cfg["resolved_commit"] = commit
        print(f"[checkout] config '{cfg['name']}': {ref} -> {commit[:12]} at {dest}")
    for extra in cfg.get("extra_checkouts") or []:
        if not extra.get("package"):
            raise SystemExit(f"Config '{cfg['name']}': each extra_checkouts entry needs 'package'.")
        if bool(extra.get("path")) == bool(extra.get("git_ref")):
            raise SystemExit(f"Config '{cfg['name']}', extra checkout '{extra['package']}': "
                             "give either path or repo + git_ref.")
        if extra.get("git_ref"):
            if not extra.get("repo"):
                raise SystemExit(f"Config '{cfg['name']}', extra checkout '{extra['package']}': "
                                 "git_ref needs repo (a git clone).")
            dest = (args.out_dir / "checkouts" / f"{cfg['name']}.{extra['package']}").resolve()
            extra["resolved_commit"] = git_worktree(Path(extra["repo"]).resolve(), extra["git_ref"], dest)
            extra["path"] = str(dest)
            print(f"[checkout] config '{cfg['name']}', {extra['package']}: {extra['git_ref']} -> "
                  f"{extra['resolved_commit'][:12]} at {dest}")


PROVENANCE_ENV = ["PYTHONPATH", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"]

# See matmul_noise/matmul_noise.py.
MATMUL_NOISE_DIR = Path(__file__).resolve().parent.parent / "matmul_noise"


def matmul_noise_env(cfg: dict, config_dir: Path) -> dict[str, str]:
    """Environment for a config's `matmul_noise: {ulp, seed, ops}` (seed 0 and ops 'matmul' by default)."""
    noise = cfg["matmul_noise"]
    unknown = set(noise) - {"ulp", "seed", "ops"}
    if unknown or "ulp" not in noise:
        raise SystemExit(f"Config '{cfg['name']}': matmul_noise needs 'ulp' and accepts 'seed', 'ops'; "
                         f"got {sorted(noise)}")
    return {"OF3_MATMUL_NOISE_ULP": str(noise["ulp"]), "OF3_MATMUL_NOISE_SEED": str(noise.get("seed", 0)),
            "OF3_MATMUL_NOISE_OPS": str(noise.get("ops", "matmul")),
            "OF3_MATMUL_NOISE_REPORT": str(config_dir / "matmul_noise_report")}

_VERSIONS_PY = """\
import platform, torch
print("PYTHON", platform.python_version())
print("TORCH", torch.__version__, "hip", torch.version.hip, "cuda", torch.version.cuda)
try:
    import triton
    print("TRITON", triton.__version__)
except ImportError:
    print("TRITON none")
print("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
"""


def package_provenance(pkg: str, work: Path) -> str:
    """
    Shell commands printing where `pkg` is imported from, the git commit of that
    checkout and its changed and untracked files, and writing its full uncommitted
    diff to work/provenance.diff (openfold3) or work/provenance.<pkg>.diff. Exits
    nonzero if the package can't be imported.
    """
    label = "OF3" if pkg == "openfold3" else pkg
    diff = work / ("provenance.diff" if pkg == "openfold3" else f"provenance.{pkg}.diff")
    return (f"d=$(python3 -c 'import {pkg}, os; print(os.path.dirname({pkg}.__file__))') || exit 1; "
            f"echo {label}_IMPORTED_FROM $d; "
            f"(cd \"$d\" || exit; echo {label}_COMMIT $(git rev-parse HEAD 2>/dev/null || echo unknown); "
            f"git status --porcelain 2>/dev/null | sed 's/^/{label}_DIRTY /'; "
            f"git diff HEAD 2>/dev/null > {diff})")


def provenance_lines(packages: list[str], env: dict, work: Path) -> str:
    """
    Shell commands recording each package's checkout (see package_provenance),
    then the config's env variables plus PROVENANCE_ENV as seen by the job, and
    the Python/torch/Triton versions and GPU. Exits nonzero if a package can't be
    imported.
    """
    # Explicit exits rather than set -e, which bash ignores where the caller tests the status.
    cmds = ["echo HOST $(hostname)", *(package_provenance(pkg, work) for pkg in packages)]
    for key in dict.fromkeys([*env, *PROVENANCE_ENV]):
        cmds.append(f"printf 'ENV %s=%s\\n' {key} \"${{{key}-<unset>}}\"")
    cmds.append(f"python3 -c {shlex.quote(_VERSIONS_PY)} || exit 1")
    return "; ".join(cmds)


RUN_SETTINGS = "run_settings.yaml"


def run_settings(cfg: dict, args) -> dict:
    """The config as given plus the run options that decide what each target's predictions are."""
    return {"config": copy.deepcopy(cfg), "bundle": str(args.bundle), "seeds": args.seeds,
            "samples": args.samples, "checkpoint": args.checkpoint}


def check_run_settings(config_dir: Path, settings: dict) -> None:
    """
    Refuse to run a config into a directory with results made with other settings:
    finished predictions there are kept (see pending) and finished configs are
    reused (--reuse-existing), so they would be mixed with or stand in for the
    new ones.
    """
    path = config_dir / RUN_SETTINGS
    if not path.exists():
        return
    old = yaml.safe_load(path.read_text())
    changed = sorted(k for k in old.keys() | settings.keys() if old.get(k) != settings.get(k))
    if changed:
        raise SystemExit(f"[run] {config_dir} has results from a run with different {', '.join(changed)} "
                         f"(see {path}). Use another --out-dir, or remove {config_dir} to start it again.")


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


# Consecutive targets of one category in a work order are predicted together, at most this
# many per run_openfold call.
ORDER_BATCH = 10
Batch = tuple[str, list[str]]   # (category, target names), one run_openfold call per seed


def ordered_batches(order: list[tuple[str, str]], n_shards: int) -> list[list[Batch]]:
    """
    Split a work order of (category, target) into batches of consecutive targets of one
    category (at most ORDER_BATCH), dealt round-robin to n_shards shards, so each shard
    works through the order and every config follows it whatever its shard count.
    """
    batches: list[Batch] = []
    for cat, name in order:
        if batches and batches[-1][0] == cat and len(batches[-1][1]) < ORDER_BATCH:
            batches[-1][1].append(name)
        else:
            batches.append((cat, [name]))
    shards: list[list[Batch]] = [[] for _ in range(n_shards)]
    for i, b in enumerate(batches):
        shards[i % n_shards].append(b)
    return [sh for sh in shards if sh]


def shard_batches(resolved: dict, n_shards: int) -> list[list[Batch]]:
    """Per shard, its batches in the order to run them: the work order if given, else by category."""
    if resolved.get("order"):
        return ordered_batches(resolved["order"], n_shards)
    if n_shards == 1:
        groups = [{cat: sorted(json.loads(Path(p).read_text())["queries"])
                   for cat, p in resolved["queries"].items()}]
    else:
        groups = shard_assignment(resolved, n_shards)
    return [sorted(g.items()) for g in groups]


def write_config_jobs(cfg: dict, resolved: dict, args, config_dir: Path) -> dict[str, Path]:
    """
    Job scripts for one config: {job_name: script}. With --shards 1, one job runs
    inference and scoring for every target. With more shards (the config's own
    `shards`, else --shards), each job handles its share of the targets (inference +
    per-structure scoring); collation runs once all shards are done (see
    collate_config). Each job predicts its batches (see shard_batches) in order.
    """
    config_dir.mkdir(parents=True, exist_ok=True)
    runner = deep_merge(deep_merge(resolved["runner"], RUNNER_DEFAULTS), cfg.get("runner_overrides") or {})
    seeds = cfg.get("seeds") or args.seed_list
    if isinstance(seeds, str):
        seeds = [int(x) for x in seeds.split(",") if x.strip()]
    runner.setdefault("experiment_settings", {})["seeds"] = list(seeds)
    # pending() decides what to run; OF3's own check would skip a target as soon
    # as all its seeds exist in its output dir.
    runner["experiment_settings"]["skip_existing"] = False
    (config_dir / "runner.yaml").write_text(yaml.safe_dump(runner, sort_keys=False))
    # Inference runs one seed at a time (see the predict loop below). OF3 takes
    # the seeds from the runner yaml, not the query file, so each seed gets one.
    seed_runners = {}
    for seed in seeds:
        seed_runners[seed] = config_dir / f"runner.seed_{seed}.yaml"
        seed_runners[seed].write_text(yaml.safe_dump(
            deep_merge(runner, {"experiment_settings": {"seeds": [seed]}}), sort_keys=False))
    if cfg.get("matmul_noise"):
        cfg["env"] = {**(cfg.get("env") or {}), **matmul_noise_env(cfg, config_dir)}
    (config_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    ckpt = cfg.get("checkpoint") or args.checkpoint
    env = cfg.get("conda_env") or args.of3_env
    exports = "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in (cfg.get("env") or {}).items())
    if cfg.get("matmul_noise"):
        exports += f"export PYTHONPATH={shlex.quote(str(MATMUL_NOISE_DIR))}${{PYTHONPATH:+:$PYTHONPATH}}\n"
    extras = cfg.get("extra_checkouts") or []
    # Last export ends up first on PYTHONPATH: the OF3 checkout, then extra checkouts in order.
    for path in [x["path"] for x in reversed(extras)] + ([cfg["pythonpath"]] if cfg.get("pythonpath") else []):
        exports += f"export PYTHONPATH={shlex.quote(path)}${{PYTHONPATH:+:$PYTHONPATH}}\n"
    packages = ["openfold3", *(x["package"] for x in extras)]

    all_queries = {cat: json.loads(Path(p).read_text())["queries"] for cat, p in resolved["queries"].items()}
    n_shards = max(1, int(cfg.get("shards") or args.shards))
    groups = shard_batches(resolved, n_shards)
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
        tool = f"{shlex.quote(sys.executable)} {shlex.quote(str(TOOL))}"
        score_cmd = (
            f"{tool} score --config-dir {config_dir} --pred-root {pred_root} "
            f"--tag {tag or 'main'} --bundle {args.bundle} --bench-repo {args.bench_repo} "
            f"--conda-sh {args.conda_sh} --ost-env {args.ost_env} --of3-env {env} "
            f"--workers {args.workers} --name {shlex.quote(cfg['name'])} "
            f"--categories {shlex.quote(str(args.categories))} --samples {args.samples}"
            + "".join(f" --{flag.replace('_', '-')} {shlex.quote(getattr(args, flag))}"
                      for flag in ("ost_hook", "dockq_hook") if getattr(args, flag))
        )
        for b, (cat, names) in enumerate(group):
            (inputs / f"query_{b:03d}_{cat}.json").write_text(json.dumps(
                {"seeds": list(seeds), "queries": {n: all_queries[cat][n] for n in names}}, indent=1))
        # Seeds are the outer loop, so a job stopped partway (preemption, time limit)
        # leaves the first seeds done and scored for every target. OF3 writes into
        # staging/; pending moves each finished (target, seed) folder from there into
        # predictions/ with a rename, so scoring never sees a partly written one.
        for seed in seeds:
            for b, (cat, names) in enumerate(group):
                staging = work / "staging" / f"seed_{seed}" / cat
                pending = (f"{tool} pending --query-json {inputs}/query_{b:03d}_{cat}.json "
                           f"--pred-dir {pred_root}/{cat} "
                           f"--samples {args.samples} --seed {seed} --staging {staging}")
                predict = (f"run_openfold predict --runner_yaml {seed_runners[seed]} --inference_ckpt_path {ckpt} "
                           f"--output_dir {staging} --num_diffusion_samples {args.samples} "
                           f"--use_msa_server=False --cluster_environment local")
                # A crash (e.g. a segfault on one large target) ends the whole predict call and
                # loses the targets after it. So: run the unfinished targets, retry the ones
                # still unfinished, then run any left one at a time. Finished (target, seed)
                # pairs are never re-run, which also makes re-running a failed or preempted
                # shard cheap.
                predict_lines.append(textwrap.dedent(f"""\
                    echo "=== predict {cat} seed {seed} ({len(names)} targets) ==="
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
                    if [ -n "$LEFT" ]; then echo "UNPREDICTED {cat} seed {seed}: $LEFT" | tee -a {work}/unpredicted.txt; FAILED="$FAILED {cat}"; fi
                    """))
            predict_lines.append(f"echo '=== score seed {seed} ==='\n"
                                 f"{score_cmd} --phase run || echo \"scoring exited with $?\"\n")
        score_cmd += f" --phase {'run' if sharded else 'all'}"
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
            "# Record exactly which code and environment this config runs with.",
            f"( {provenance_lines(packages, cfg.get('env') or {}, work)} ) > {work}/provenance.txt "
            f"|| {{ cat {work}/provenance.txt; exit 1; }}",
            f"cat {work}/provenance.txt",
            *([f"cp {work}/provenance.txt {work}/provenance*.diff {config_dir}/"] if sharded else []),
            f"rm -f {work}/unpredicted.txt {work}/DONE   # rewritten below",
            'FAILED=""',
            *predict_lines,
            "echo '=== score ==='",
            score_cmd,
            'SCORE_RC=$?',
            # Targets that still fail after the retries (listed in unpredicted.txt) are a
            # property of the code under test, not of the job; the job counts as done.
            f'if [ $SCORE_RC -eq 0 ]; then touch {work}/DONE; fi',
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
            # Appended, so a re-run into the same out-dir keeps the earlier runs'
            # failure reasons (failure_reasons reads the last block per target). The
            # "=== " header ends the previous run's last block.
            log = open(script.parent / "job.local.out", "a")   # script.parent = config or shard folder
            log.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} start {script} ===\n")
            log.flush()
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


def run_jobs(jobs: dict[str, Path], args) -> dict[str, int]:
    launcher = args.launcher
    if launcher == "auto":
        launcher = "slurm" if shutil.which("sbatch") else "local"
    if launcher == "slurm":
        return submit_all_and_wait(jobs)
    gpus = [g.strip() for g in (args.local_gpus or "").split(",") if g.strip()]
    return run_all_locally(jobs, gpus)


def failure_reasons(config_dir: Path) -> dict[str, str]:
    """
    {(category, TARGET): reason} for targets that still failed when run alone, read
    from the job logs (single job or shards, newest log wins): segfault, out of
    memory, time limit, featurization/runtime error, or unknown.
    """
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


def seed_finished(pred_dir: Path, name: str, seed: int, samples: int) -> bool:
    """
    Whether every sample of (target, seed) is written. OF3 writes each sample's
    aggregated confidences after its structure, so a parseable aggregated file
    means the structure file is complete too (a job killed mid-write leaves the
    pair unfinished).
    """
    seed_dir = pred_dir / name / f"seed_{seed}"
    for s in range(1, samples + 1):
        prefix = seed_dir / f"{name}_seed_{seed}_sample_{s}"
        agg = Path(f"{prefix}_confidences_aggregated.json")
        if not (Path(f"{prefix}_model.cif").exists() and agg.exists()):
            return False
        try:
            json.loads(agg.read_text())
        except json.JSONDecodeError:
            return False
    return True


def promote_finished(staging: Path, pred_dir: Path, seed: int, samples: int) -> None:
    """
    Move each finished <target>/seed_<seed> folder from OF3's output dir `staging`
    into `pred_dir` with a rename, so `pred_dir` (which scoring reads) only ever
    holds complete (target, seed) folders.
    """
    if not staging.exists():
        return
    for q in sorted(p for p in staging.iterdir() if p.is_dir()):
        src = q / f"seed_{seed}"
        if not src.is_dir() or not seed_finished(staging, q.name, seed, samples):
            continue
        dest = pred_dir / q.name / f"seed_{seed}"
        if dest.exists():
            raise SystemExit(f"[pending] {dest} exists; not replacing it with {src}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.rename(src, dest)


def pending(args) -> int:
    """
    (internal) Targets of a query file whose --seed is not finished yet, so an
    interrupted job resumes without redoing finished (target, seed) pairs. First
    promotes finished folders from --staging (see promote_finished). Prints the
    targets (--list), or writes them as a query file (--out). Exit code 3 if none.
    """
    if args.staging:
        promote_finished(Path(args.staging), Path(args.pred_dir), args.seed, args.samples)
    q = json.loads(Path(args.query_json).read_text())
    names = [n for n in q["queries"] if not seed_finished(Path(args.pred_dir), n, args.seed, args.samples)]
    if args.only:
        names = [n for n in names if n == args.only]
    if not names:
        return 3
    if args.list:
        print("\n".join(names))
    if args.out:
        # OF3 takes the seeds from the runner yaml; these are informational.
        Path(args.out).write_text(json.dumps(
            {**q, "seeds": [args.seed], "queries": {n: q["queries"][n] for n in names}}, indent=1))
    return 0
