# How to compare two OpenFold3 versions, start to finish

This guide walks through one complete comparison with `of3_accuracy_comparison.py`:
setting up a separate workspace and environments, checking the setup with a quick
test, running the comparison, reading the results, recovering from failures, and
cleaning up. `README.md` documents each option; this guide shows how the pieces fit together.

The worked example compares a baseline with two candidates, so you can see both
kinds of result before you test a real change:

- `harmless`: a change you make yourself that cannot affect predictions (one added
  comment line). The tool should find no change.
- `recycles_1`: the baseline code with 1 trunk recycle instead of 10. This one is known
  to be worse and checks that the tool notices a real loss.

Once this works, test your own change by swapping it in for `harmless` (section 4).

Commands below use shell variables for everything specific to your machine. Set them
once in your shell:

```bash
export W=/path/to/workspace                 # a new, empty folder for this comparison
export BENCH=/path/to/openfold-3-benchmarking  # your clone of this repo
export CKPT=/path/to/of3-checkpoint.pt      # an OpenFold3 checkpoint
export OF3_ENV=your-openfold3-env           # an existing conda env that runs OpenFold3 inference
export CONDA_BASE=$(conda info --base)
export CONDA_SH=$CONDA_BASE/etc/profile.d/conda.sh
```

## 1. Before you start

You need:

- A CUDA GPU. As a rough guide, one seed (5 samples) of one target took 1-2 minutes
  on an NVIDIA GB10. FB-mini (27 targets) at the default 5 seeds is then roughly
  3-4 GPU-hours per config, so a baseline plus two candidates is about 10 hours on
  one GPU.
- conda (Miniforge or similar) with `mamba`.
- A conda env that can already run OpenFold3 inference (`run_openfold predict`): `$OF3_ENV`.
- An OpenFold3 checkpoint: `$CKPT`.
- About 4 GiB for the FB-mini bundle, plus a few GiB of predictions per config.
- The AWS CLI to download the bundle (no credentials needed).

## 2. Create a separate workspace

Keep everything for the comparison in one folder, apart from the clones you work in
day to day. Then nothing touches your working checkouts and environments, and cleanup
is short (section 9).

```bash
mkdir -p $W/bundles $W/configs $W/runs $W/logs
```

### The benchmarking repo

Check out the version of this repo that has the tool as a worktree inside the workspace:

```bash
git -C $BENCH fetch origin
git -C $BENCH worktree add --detach $W/openfold-3-benchmarking origin/main
```

### A dedicated openfold-3 clone

The tool checks out each config's `git_ref` as a worktree of `--of3-repo` and runs
`git fetch --all` there first. Use a fresh clone with a single remote, not your working
clone:

- `git fetch --all` contacts every remote. A working clone with many forks added is slow
  to fetch and may ask for SSH keys.
- `git_ref: origin/main` only works if the remote is called `origin`.
- The worktrees are registered in this clone, so your working clone stays clean.

```bash
git clone https://github.com/aqlaboratory/openfold-3.git $W/openfold-3
```

### The benchmark bundle

```bash
aws s3 sync --no-sign-request \
  s3://openfold3-data/benchmarking/prepared_benchmarks/FB-mini/ $W/bundles/FB-mini/
```

FB-mini has 3 targets in each of 9 categories (3.4 GiB). Use
`FB-all-no-protein-ligand` when you need a verdict (see section 6).

## 3. Environments

Two conda envs are used:

| Env | Used for | Name in this guide |
|---|---|---|
| Scoring | OpenStructure (lDDT, DockQ for protein interfaces, lDDT-PLI), collation, analysis | `ost` |
| Inference | `run_openfold predict`, **and** DockQ scoring for protein-DNA/RNA | `of3-acc` |

### Scoring env (`ost`)

If you already have conda, one command is enough (`setup_ost_env.sh` would install a
second Miniforge):

```bash
mamba create -y -n ost -c conda-forge -c bioconda \
  python=3.12 openstructure pandas scipy seaborn matplotlib pyyaml click pydantic tqdm
conda run -n ost ost --version     # e.g. OpenStructure 2.12.0
```

bioconda has OpenStructure builds for linux-64 and linux-aarch64. The tool detects the
OST version's LDDT-PLI flag by itself.

### Inference env (`of3-acc`): a clone of your OpenFold3 env

Clone your existing OpenFold3 env, so that nothing installed for the comparison changes
the env you work in:

```bash
conda create -y -n of3-acc --clone $OF3_ENV
```

Each config's code is put first on `PYTHONPATH` (from its worktree or `pythonpath`), so
the `openfold3` package installed in the env doesn't matter. Its dependencies (PyTorch,
Triton, etc.) do.

**Extra packages for DockQ scoring.** Protein-DNA and protein-RNA interfaces are scored
by `scripts/foldbench_dockq/run_DockQ.py`, which runs in the inference env. It imports
`openfold3` to read mmCIF files and uses the DockQ copy bundled in this repo, which needs
`biopython` and `parallelbar`. Install them **without dependencies**: the PyPI `DockQ`
package pins `numpy<2`, and letting a resolver follow it would downgrade numpy under
PyTorch. You don't need the PyPI `DockQ` package at all.

```bash
conda run -n of3-acc python -m pip install --no-deps biopython parallelbar
# Envs built from conda-forge often have no pip ("No module named pip"). Then use uv:
#   uv pip install --python $CONDA_BASE/envs/of3-acc/bin/python --no-deps biopython parallelbar
(cd $W/openfold-3-benchmarking/scripts/foldbench_dockq && conda run -n of3-acc python -c "import run_DockQ; print('DockQ OK')")
```

The bundled DockQ prints "Invoking DockQ as script rather than binary". That's expected
on Linux: it uses its slower pure-Python fallback.

**Dependencies of the change you test.** If your change adds a dependency, install it
in the env that config uses. You can use the same env (if the dependency changes nothing
for the baseline) or a separate clone, selected with `conda_env:` in that config.
Installing with `--no-deps` keeps the env's torch and triton as they are. The worked
example needs no extra dependencies.

**Machine-specific settings.** Put environment variables the GPU stack needs on the env
itself, so every activation, including the tool's jobs, gets them. Example: conda-forge
Triton on an aarch64 Blackwell machine could not find `ptxas`, so every prediction
failed with `expected str, bytes or os.PathLike object, not NoneType` inside
`triton/backends/nvidia/compiler.py`. The fix was:

```bash
conda env config vars set -n of3-acc \
  TRITON_PTXAS_BLACKWELL_PATH=$CONDA_BASE/envs/of3-acc/bin/ptxas \
  TRITON_PTXAS_PATH=$CONDA_BASE/envs/of3-acc/bin/ptxas
```

Check the inference env before running anything:

```bash
conda run -n of3-acc python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 4. The change to test, and configs

### Pick the baseline commit

Pin the baseline to one commit, so reruns use the same code:

```bash
BASE=$(git -C $W/openfold-3 rev-parse origin/main)
echo $BASE
```

For a real change, the baseline should be the code the change started from: the
branch's **merge-base** with main (`git merge-base <branch> origin/main`), not `main`
itself. Otherwise everything that landed on main since the branch was created counts
as part of the change.

If you write `git_ref: main`, note that the tool's `git fetch` updates `origin/main`,
not your local `main` branch. Use `origin/main` or a commit hash.

### Make the harmless change

Make a branch off the baseline in the dedicated clone and add a comment line:

```bash
git -C $W/openfold-3 worktree add -b howto-harmless $W/harmless-change $BASE
echo "# Harmless change for the accuracy-comparison how-to." >> $W/harmless-change/openfold3/__init__.py
git -C $W/harmless-change commit -am "How-to: harmless comment change"
```

A comment cannot change predictions, so this candidate should match the baseline. A
pull request that only touches CI, tests or documentation works the same way.

### The configs

Write the configs into `$W/configs`, not into the repo checkout:

```bash
cat > $W/configs/baseline.yml <<EOF
name: baseline
git_ref: $BASE
EOF

cat > $W/configs/harmless.yml <<EOF
name: harmless
git_ref: howto-harmless
EOF

cat > $W/configs/recycles_1.yml <<EOF
name: recycles_1
git_ref: $BASE
runner_overrides:
  model_update:
    custom:
      architecture:
        shared:
          num_recycles: 1
EOF
```

Each config names its code in one of two ways:

- `git_ref`: a branch, tag or commit in `--of3-repo`. The tool creates its own worktree
  under `<out-dir>/checkouts/<name>`. Reproducible; use this for the baseline.
- `pythonpath`: an existing checkout, used as it is (uncommitted edits included). Handy
  for a branch you already have checked out elsewhere.

To test your own change later, replace `harmless.yml` with a config that points at
your branch (`git_ref`) or checkout (`pythonpath`), and set the baseline to its
merge-base.

The configs in `configs/sensitivity/` are more known-worse examples (fewer recycles,
fewer diffusion steps). Set their `git_ref` to your baseline commit before using them,
so the runner setting is the only difference.

### Check what the bundle's runner settings exercise

The bundle's `runner.yaml` is merged with each config's `runner_overrides`. Read it, so
you know what your change actually runs:

```bash
cat $W/bundles/FB-mini/runner.yaml
```

For example, FB-mini sets `num_recycles: 10` (not the model default of 3) and leaves
the kernel settings alone, so inference uses OpenFold3's defaults. A change behind a
setting that is off would not be exercised unless you enable it in `runner_overrides`
for **all** configs.

## 5. Quick test first

Before the multi-hour run, run one target per category, with one seed and one sample.
This takes minutes and shows whether inference, both scorers and the analysis work:

```bash
conda activate ost
cd $W/openfold-3-benchmarking/accuracy_comparison
python3 of3_accuracy_comparison.py run \
  --bundle $W/bundles/FB-mini --of3-repo $W/openfold-3 \
  --baseline $W/configs/baseline.yml \
  --candidate $W/configs/harmless.yml --candidate $W/configs/recycles_1.yml \
  --targets monomer_protein,interface_protein_dna,interface_protein_ligand --per-category 1 \
  --seeds 0 --samples 1 \
  --checkpoint $CKPT --conda-sh $CONDA_SH \
  --of3-env of3-acc --ost-env ost --launcher local \
  --workers $(( $(nproc) - 2 )) \
  --out-dir $W/runs/smoke 2>&1 | tee $W/logs/smoke.log
```

These three categories cover all three scoring paths: OST protein, OST ligand, and DockQ
for nucleic acids.

**Then check, don't just look at the exit code.** At the moment `run` exits 0 even if
every job failed, and reports "nothing to compare". Check these things:

1. **Job exit codes**: lines like `[local] 'baseline' finished with exit code 0`. Any
   non-zero code needs a look in `configs/<name>/job.local.out`.
2. **Structures predicted**:
   ```bash
   find $W/runs/smoke/configs -name "*_model.cif" | wc -l    # 3 targets x 3 configs = 9
   ```
3. **Scores collated**: every `configs/<name>/collated/<category>.csv` should have rows.
   An empty CSV means scoring failed; the error is in `job.local.out` after `=== score ===`.
4. **Provenance**: each config imported the code you meant:
   ```bash
   grep -h "OF3_IMPORTED_FROM\|OF3_COMMIT" $W/runs/smoke/configs/*/provenance.txt
   ```

5. **For the worked example: harmless matches the baseline.** Same code, same seed,
   so the structures should be byte-identical:
   ```bash
   S=$W/runs/smoke/configs
   cmp <(find $S/baseline/predictions -name "*_model.cif" | sort | xargs cat) \
       <(find $S/harmless/predictions -name "*_model.cif" | sort | xargs cat) \
     && echo "identical" || echo "differ"
   ```
   If they differ, inference on your machine is not deterministic for a fixed seed
   (see section 7).

A good quick test has scores in every collated CSV and INCONCLUSIVE outcomes with
`nan` intervals. With one target per category no interval can be computed, which is
expected. `recycles_1` scores differ from the baseline's, but with one sample the
direction is noise; some may even be higher.

## 6. The full run

Use the same command without `--targets`, `--per-category`, `--seeds` and `--samples`
(defaults: all targets, seeds 0-4, 5 samples), a new `--out-dir`, and the frozen
calibration file:

```bash
python3 of3_accuracy_comparison.py run ... \
  --calibration calibration/FB-mini.yml \
  --out-dir $W/runs/fbmini-full 2>&1 | tee $W/logs/fbmini-full.log
```

Run it in `tmux`/`screen` or with `nohup`; it runs for hours. With several GPUs, add
`--shards N --local-gpus 0,1,...`. On a Slurm cluster, leave out `--launcher local`
and pass `--account` / `--partition`.

### Watching progress

- Per-config job log: `configs/<name>/job.local.out` (or `job.<shard>.<jobid>.out` on
  Slurm). The `=== predict <category> ===` and `--- <category>: attempt N ---` lines
  show where it is.
- Structures written so far:
  ```bash
  watch -n 30 'for d in $W/runs/fbmini-full/configs/*/; do echo "$(basename $d): $(find $d/predictions -name "*_model.cif" | wc -l)"; done'
  ```
- OpenFold3 errors for a target: `configs/<name>/predictions/<category>/logs/predict_err_rank0.log`.

### FB-mini cannot pass

A category needs at least 10 compared targets to pass, and FB-mini has 3 per category.
On FB-mini a harmless change comes out **INCONCLUSIVE** ("screen only"), never PASS,
while a clearly bad change can still come out **WORSE**. Use FB-mini as a quick screen
and `FB-all-no-protein-ligand` (983 targets) for a verdict.

## 7. Results

In `--out-dir`:

| File | Contents |
|---|---|
| `report.md` | Overall result per candidate, one row per category (outcome and reason), then coverage, prediction failures, and the detail tables |
| `summary.csv`, `paired.csv`, `success.csv`, `by_unit.csv`, `reliability.csv` | The same numbers as tables |
| `plots/overview.png` | Each category's distribution-change ratio against the threshold |
| `plots/<cand>_vs_<base>.pdf` | Per-target score distributions, baseline next to candidate |
| `plots/pairplots_<cand>_vs_<base>.pdf` | Metric pairplots per category |
| `configs/<name>/collated/*.csv` | Per-structure scores for one config |

To put scores next to each other quickly (from the `ost` env):

```python
import os
import pandas as pd
run = os.path.expandvars("$W/runs/fbmini-full")
for cfg in ["baseline", "harmless", "recycles_1"]:
    d = pd.read_csv(f"{run}/configs/{cfg}/collated/monomer_protein.csv")
    print(cfg, d["lddt_score"].mean().round(3))
```

How to read the outcomes (see `README.md` for the statistics):

- **WORSE**: the mean change or a success rate dropped beyond its margin.
- **NO DETECTABLE CHANGE** / **CHANGED, WITHIN MARGIN** / **IMPROVED**: these pass.
- **INCONCLUSIVE**: the data can't show non-inferiority (too few targets, or the interval
  is too wide).
- **INCOMPLETE**: the candidate failed to predict more than 2% of what the baseline predicted.

What to expect from the worked example:

- `harmless`: scores equal to the baseline's. On the full benchmark that gives NO
  DETECTABLE CHANGE, and the reason adds "scores identical to the baseline". On FB-mini
  it is INCONCLUSIVE, and that note does not appear (it is only added to passing
  outcomes), so compare the CSVs or structures directly (section 5, check 5).
- `recycles_1`: WORSE in at least some categories. Going from 10 recycles to 1 is a
  large change.

If `harmless` does *not* match the baseline, inference on your machine is not
deterministic for the same seed. Keep that in mind when reading results for real
changes: the tool's margins and distribution threshold allow for small differences, but
you then can't use "identical scores" as a check.

To redo the analysis without rerunning anything (e.g. with another calibration file),
add `--analyze-only`.

## 8. When something fails

| Problem | What to do |
|---|---|
| A config's predictions are fine but its scoring failed (e.g. a missing package) | Fix the env, then rescore that config alone (below) and run `--analyze-only` |
| Some targets failed to predict | They are listed in `report.md` with the reason from the log. Rerun with `--reuse-existing --retry-unfinished` to predict only the missing ones |
| Adding a candidate to an existing run | Rerun with the new `--candidate` and `--reuse-existing`; configs that already have results are not rerun |
| Starting a run over | Delete the run folder, then `git -C $W/openfold-3 worktree prune` (the old checkouts are still registered) |

Rescoring one config:

```bash
S=$W/runs/smoke/configs/baseline
python3 of3_accuracy_comparison.py score --config-dir $S --pred-root $S/predictions \
  --phase all --tag main --bundle $W/bundles/FB-mini \
  --conda-sh $CONDA_SH --ost-env ost --of3-env of3-acc \
  --workers $(( $(nproc) - 2 )) --name baseline
```

## 9. Cleanup

Everything lives in the workspace folder and two conda envs:

```bash
# The benchmarking-repo worktree (registered in your clone of this repo)
git -C $BENCH worktree remove --force $W/openfold-3-benchmarking

# Run outputs, checkouts, the openfold-3 clone, the harmless-change branch and the bundle
rm -rf $W

# The envs
conda env remove -y -n of3-acc
conda env remove -y -n ost
```

Your own OpenFold3 env and clones were never modified, so there is nothing else to undo.
