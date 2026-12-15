# OF3 statistical accuracy comparison

Checks whether a change to OpenFold3 (a kernel, an optimization, a refactor)
changes prediction accuracy. It runs the same benchmark inputs with a baseline
version of the code and a candidate version (your change), scores both against
experimental structures with this repository's scripts, and reports per
benchmark category whether accuracy changed beyond normal variation.

It uses, unchanged:

- Inputs: benchmark bundles in `s3://openfold3-data/benchmarking/prepared_benchmarks/`
  (e.g. `FB-mini`, 27 FoldBench targets, 3 per category, or
  `FB-all-no-protein-ligand`, about 1,000 targets), with MSAs, templates and
  reference structures.
- Scoring: `scripts/run_ost.py` and `foldbench_dockq/run_DockQ.py` from this
  repository; their outputs are read the way `collate_ppi.py`, `collate_pli.py`
  and `collate_DockQ.py` read them.

`of3_accuracy_comparison.py` adds running two code versions (locally or
through Slurm, optionally split across GPUs) and the statistical comparison.

## Files

- `of3_accuracy_comparison.py` - the tool (command line).
- `accuracy_ab/` - the package behind it: `run.py` runs OpenFold3; `score.py`, `analyze.py` and the rest work on prediction manifests and score tables of any model (see scoring and analysis for other models).
- `accuracy_ab/categories/foldbench.yml` - how each category is scored and judged (scorer, primary metric, success rules, margins); `--categories` selects another file.
- `compare_predictions.py` - prediction-vs-prediction agreement between two runs.
- `configs/baseline.yml`, `configs/candidate.yml` - config templates for the two code versions (edit `candidate.yml`).
- `configs/sensitivity/` - configs that reduce accuracy by graded amounts, for testing the comparison itself (see sensitivity testing).
- `configs/harmless/` - harmless changes that only reorder arithmetic, for calibration (see calibration).
- `calibration/FB-mini.yml`, `calibration/FoldBench-no-ligand.yml` - frozen thresholds and margins (see calibration).
- `tests/` - tests of the statistics and job splitting on synthetic data (`pytest tests/` or `python3 tests/test_statistics.py`).
- `setup_ost_env.sh` - optional: creates an OpenStructure (`ost`) conda env from bioconda, as an alternative to building OST from source (see the main README).

## One-time setup

You need a machine with one or more GPUs, and:

1. An OpenFold3 conda env (inference) and a clone of openfold-3 to check out
   branches from.
2. An OpenStructure env (the main README's instructions, or
   `bash setup_ost_env.sh <install-dir>`), with `pandas scipy seaborn
   matplotlib pyyaml` for the comparison. OST 2.8 and newer work; the tool
   picks the right flags for the installed version. Without conda, pass
   `--ost-hook` and `--dockq-hook` instead: a command prefix that runs a command
   in the OpenStructure environment, and in one with the DockQ dependencies
   (e.g. `--ost-hook "apptainer exec ost.sif"`, or `--ost-hook ""` for the
   current environment).
3. `pip install biopython parallelbar` in the OpenFold3 env (DockQ scoring).
4. The benchmark bundle and a checkpoint:

   ```bash
   aws s3 sync s3://openfold3-data/benchmarking/prepared_benchmarks/FB-mini/ bundles/FB-mini/ --no-sign-request
   aws s3 cp s3://openfold3-data/openfold3-parameters/of3-ob-2025-06-30-174k.pt . --no-sign-request
   ```

   Use a checkpoint your OF3 code can load: current `main` cannot load the
   older `of3-p2-*` checkpoints.

## Running a comparison

Edit `configs/candidate.yml` to point at your branch:

```yaml
name: candidate
git_ref: my-optimization-branch
```

Git is not required. If your change is only a local, possibly uncommitted
checkout, point at it directly instead:

```yaml
name: candidate
pythonpath: /path/to/your/local/openfold3/checkout
```

Then, from this folder (`accuracy_comparison/`) in the `ost` env:

```bash
python3 of3_accuracy_comparison.py run \
  --bundle bundles/FB-mini \
  --of3-repo openfold-3 \
  --baseline configs/baseline.yml --candidate configs/candidate.yml \
  --checkpoint of3-ob-2025-06-30-174k.pt \
  --conda-sh /path/to/conda/etc/profile.d/conda.sh \
  --out-dir runs/my-optimization
```

This checks out each config's git ref, runs inference and scoring for each
config, and writes the comparison. Where the jobs run:

- **On this machine** (the default when Slurm is not available): configs run
  one after another; pass `--local-gpus 0,1` to run them in parallel, one per
  GPU.
- **Through Slurm** (the default when `sbatch` is available): one job per
  config, all submitted at once; the tool waits for them to finish. Force
  either mode with `--launcher local` or `--launcher slurm`.

Useful options:

- `--targets` - `all` (default), or a comma-separated list of query names
  and/or category names, e.g. `--targets 7SXP,interface_protein_ligand`.
- `--per-category N` - a fixed random subset of at most N targets per
  category (reproducible; change it with `--sample-seed`). The chosen targets
  are listed in `inputs/targets.csv`.
- `--shards N` - split each config's targets into N jobs, one GPU each, for
  large benchmark sets (targets are balanced by size). Each job scores its own
  predictions; results are collated when all shards are done. If some shards
  fail or time out, re-run the same command with `--reuse-existing` to run
  only those.
- An interrupted or preempted job can be resumed by re-running the same
  command into the same `--out-dir`: predictions are kept per target and seed,
  and only the (target, seed) pairs with missing samples are predicted again.
  A config whose settings (its config file, `--seeds`, `--samples`, the
  bundle or checkpoint) differ from those of the results already in
  `--out-dir` is refused.
- `--seeds 0,1,2,3,4 --samples 5` - defaults (25 structures per target).
- `--calibration calibration/FoldBench-no-ligand.yml` (or `calibration/FB-mini.yml`) - per-category thresholds and margins (see calibration below).
- `--threshold 0.25`, `--success-margin 0.05` - defaults used without a calibration file.
- `--analyze-only` - redo the comparison from existing outputs.
- `--strict` - exit non-zero unless the overall result is PASS (for CI). On
  FB-mini (2-6 targets per category) this always exits non-zero, because a
  category needs at least 10 targets to pass.
- `--time`, `--gres`, `--sbatch-extra` - Slurm job settings (`--sbatch-extra` adds any `#SBATCH` line).

### Configs

`--baseline` is the config everything is compared to; `--candidate` can be
repeated to compare several changes against the same baseline. Each config file supports:

```yaml
name: candidate                   # required
git_ref: my-branch                # a branch/commit/tag in --of3-repo, or:
pythonpath: /path/to/checkout     # an existing checkout (e.g. uncommitted edits)
conda_env: of3_new_env            # if the change needs different dependencies
checkpoint: /path/to/other.pt     # override --checkpoint
env: {SOME_VAR: "1"}              # extra environment variables
seeds: 5,6,7,8,9                  # override --seeds (rarely needed; compare configs on the same seeds)
runner_overrides: {...}           # merged into the bundle's runner.yaml
extra_checkouts:                  # other packages to run from source, e.g. a kernel library
  - package: some_kernels         # import name
    repo: /path/to/clone          # checked out at git_ref under --out-dir/checkouts/
    git_ref: abc1234
  - package: other_pkg
    path: /path/to/checkout       # or an existing checkout
```

Extra checkouts go on `PYTHONPATH` after the OpenFold3 checkout, in the order
listed. They must not need building (pure Python or JIT-compiled kernels).

Each job records in `configs/<name>/provenance.txt` which `openfold3` package it
imported, its commit, and its changed and untracked files; the same for each
extra checkout's package; the values of the config's `env` variables,
`PYTHONPATH` and the GPU visibility variables; and the Python, PyTorch and
Triton versions and the GPU. The full uncommitted diff of each checkout is in
`configs/<name>/provenance.diff` (`provenance.<package>.diff` for extra
checkouts). Check them if results look surprising.

## Output

In `--out-dir`:

- `report.md` - per comparison: the overall result and each category's
  outcome with the reason, then detail tables (distribution check, paired
  change, success rates), and any individual targets that moved more than the
  threshold.
- `summary.csv`, `by_unit.csv`, `success.csv`, `paired.csv`, `reliability.csv` - the
  same numbers: the distribution check for all metrics (`w1_changed` is the
  label, not a verdict), per target, the success rates, the paired analysis,
  and the structures each config could not predict, with failure reasons.
- `plots/overview.png` - every category's ratio per candidate, against the threshold.
- `plots/<candidate>_vs_<baseline>.pdf` - one page per category showing each
  target's scores (all seeds x samples) for baseline and candidate side by side,
  with medians. This is what the Wasserstein distance compares.
- `plots/pairplots_<candidate>_vs_<baseline>.pdf` - pairplots of all available
  metrics (baseline vs candidate): one page per category with all targets
  pooled, then one page per target or interface.
- `configs/<name>/manifest.csv` - every structure the config predicted or failed
  to predict (the prediction manifest), and `configs/<name>/scores.csv` - its
  scores and failures, one row per unit, structure and metric (the score table).
  Runs made with earlier versions of the tool have `collated/<category>.csv`
  instead; `--analyze-only` reads those too.
- `configs/<name>/scoring/` - per-structure OpenStructure and DockQ outputs and logs.
- `configs/<name>/job.*.out` - inference and scoring logs.

## How the verdict works

Each category has a primary metric: lDDT for monomers, DockQ for
protein-protein, peptide, antibody-antigen and protein-nucleic-acid
interfaces, and lDDT-PLI for protein-ligand. Interface metrics are computed
only for the interfaces listed in the bundle's `metadata.csv` (for example,
the antibody-antigen interface, not the heavy-light chain interface).

Each category gets one of six outcomes:

| Outcome | Meaning |
|---|---|
| **NO DETECTABLE CHANGE** | Accuracy is non-inferior and the distribution check finds no change beyond its threshold. This is not the same as identical: small real changes can land here. |
| **CHANGED, WITHIN MARGIN** | The predictions changed, but accuracy is non-inferior (e.g. a faster sampler that gives different but equally good structures). |
| **IMPROVED** | Accuracy is higher beyond the margin. Passes, but worth understanding. |
| **INCONCLUSIVE** | Non-inferiority is not shown: the interval reaches beyond the margin, fewer than 10 targets were compared, or there is nothing to compare. |
| **INCOMPLETE** | The candidate could not predict more than 2% of the structures the baseline predicted. |
| **WORSE** | The mean change or a success rate dropped beyond its margin, or results are missing. |

The overall result is **FAIL** if any category is WORSE, then **INCOMPLETE**,
then **INCONCLUSIVE**, and **PASS** only if every category passes. A real but
small loss inside the margin passes, and is listed at the top of the report as
a significant loss within the margin, so it is never hidden.

`report.md` starts with one table giving each category's outcome and the
reason, then coverage, prediction failures and the detail tables.

**What is compared.** Accuracy is compared on the structures (target, seed,
sample) that **both** configs predicted. Inference can fail on some inputs: a
crash on a large target, a time limit, an input that fails to featurize. Those
targets are listed separately with the failure reason found in the job logs,
and are always named in the outcome reason; more than 2% of the baseline's
structures missing makes the category INCOMPLETE. A coverage table shows, per
category, the targets in the bundle, predicted by each config, predicted by
both, and compared. A structure that both configs predicted but only the
baseline could score still counts against the candidate, because that reflects
the structure itself.

**One decision rule for every endpoint.** Each endpoint is a paired change
(candidate - baseline) with a 95% interval from a bootstrap over targets: each
target enters with its seed-averaged change, and all interfaces of a target
are resampled together, so they are not counted as independent evidence. With
few targets the percentile interval is widened by a small-sample (t) factor.
Each bound is a one-sided 97.5% bound. The change is compared with a
non-inferiority margin fixed in advance: 0.02 lDDT, 0.05 DockQ, 0.05 lDDT-PLI
and 5 points for success rates. These are roughly one to two times the spread
of a single target's scores across seeds and samples in the baseline runs
(lDDT 0.01-0.017 for monomers, DockQ 0.03-0.10 for interfaces): a change
smaller than the margin is smaller than the variation a user sees by
re-running the same target. Override per category in a calibration file.

- **WORSE** if the whole interval is below -margin, or the estimate is below
  -margin and the interval excludes 0;
- **IMPROVED** for the mirror image above +margin;
- **pass** if the interval's lower bound is at or above -margin;
- **INCONCLUSIVE** otherwise.

Only losses can fail. A true loss exactly at the margin comes out WORSE about
half the time and INCONCLUSIVE otherwise, never PASS. With fewer than 10
compared targets a category cannot pass, however clean the result looks
(identical results on two or three targets are not evidence for the whole
category); it can still be WORSE.

**The endpoints:**

1. **Mean change (primary).** Baseline and candidate run with the same seeds,
   so seed *s* of the candidate is paired with seed *s* of the baseline. Per
   target and seed, the primary metric is averaged over the samples and the
   difference taken; pairing cancels the noise both runs share.
2. **Success rates.** For DockQ categories, the fraction of predictions with
   DockQ >= 0.23 (acceptable) and >= 0.49 (medium); for protein-ligand, the
   fraction with ligand RMSD < 2 A. Paired per target and seed like the mean;
   a structure the candidate could not score counts as unsuccessful.
3. **Structures scored.** Among structures both configs predicted, those the
   scorer could score for the baseline but not for the candidate (net of the
   reverse). A scorer drops a structure when it cannot match the ligand or
   interface to the reference, which would otherwise make the candidate's
   averages look better than they are. This is a count, not an estimate: a net
   loss above 2% of the baseline's scored structures is WORSE, smaller losses
   are named in the reason, and a target or interface the candidate cannot
   score at all is WORSE.

**Distribution check (labels only).** For each target (or listed interface),
the scores of all seeds x samples form a distribution for baseline and
candidate. The tool computes the Wasserstein distance (W1) between the two,
averages it over the category's targets, and divides by the baseline's
average within-target standard deviation, floored at 0.01 (0.1 A for
RMSD-type metrics). A ratio above a fixed threshold (0.25 in the included
calibration files) marks the category CHANGED, WITHIN MARGIN instead of NO
DETECTABLE CHANGE. It never decides pass or fail. A permutation p-value for
it is also reported.

**Top-ranked sample.** The report also shows the change in the top-ranked
sample per seed (the one a user would take), with the same bootstrap and the
same rule, plus the ratio of its interval width to the mean's. It is reported
but does not gate. If one config's top-ranked sample could not be scored, it
counts as a score of 0 for that seed (not replaced by the next-ranked sample);
the number of such seeds is reported per config.

### Calibrating thresholds (recommended once per benchmark set and checkpoint)

Two frozen calibration files are included:

| File | Use for | Based on |
|---|---|---|
| `calibration/FoldBench-no-ligand.yml` | runs on full FoldBench (`FB-all-no-protein-ligand`, 983 targets) | 8 categories, no protein-ligand |
| `calibration/FB-mini.yml` | runs on FB-mini, and protein-ligand | all 9 FB-mini categories |

Both are for the `of3-ob-2025-06-30-174k` checkpoint, 5 seeds and 5 samples,
and were derived from the same two harmless changes (Triton triangle kernels
off, and one activation run in bf16). Make a new file for a different benchmark
set, checkpoint or number of seeds/samples.

To make one: baseline and candidate always run with the same seeds, so the
noise that matters is how much a change that should *not* affect accuracy still
moves the results through small numerical differences. Run one or more such
harmless changes against the baseline and derive thresholds from them. A cheap
choice is a precision change in one small layer, e.g. a checkout where the
SwiGLU activation computes in bf16 and casts back:

```yaml
# configs/harmless_bf16.yml - a numerics-only change
name: harmless_bf16
pythonpath: /path/to/openfold-3-checkout-with-swiglu-in-bf16
```

Turning the Triton triangle kernels off (`use_triton_triangle_kernels: false`
in `runner_overrides`) is also harmless, but roughly doubles inference time,
so it is not a good routine calibration run.

When the candidate is a kernel compared against the eager code, turning
kernels off is the change under test, so it can't also calibrate it. Two
harmless changes in `configs/harmless/` only change the order of arithmetic,
with no code change:

- `hipblaslt.yml` (AMD) - fp32 GEMMs through hipBLASLt instead of rocBLAS
  (`ROCBLAS_USE_HIPBLASLT=1`; `run_openfold` selects rocBLAS, which then
  dispatches to hipBLASLt). The GEMMs stay at full fp32 precision with
  `run_openfold`'s default matmul precision "high" as well as with "highest"
  on gfx950. On NVIDIA, `TORCH_BLAS_PREFER_CUBLASLT=1` is the analogous
  setting (not tested).
- `chunk16.yml` - a fixed chunk size of 16 instead of the tuned one. This
  changes outputs on MI355X (gfx950) but was bitwise identical on gfx1151, so
  check that it changes anything on other GPUs first.

Set their `git_ref` to the baseline's. Lightning's `deterministic` flag
(`pl_trainer_args.deterministic: true`) is not useful here: it gives
byte-identical outputs. Calibrate at the fp32 matmul precision the candidates
will run with: `run_openfold predict`'s default "high". A calibration with
`hipblaslt.yml` at "high" applies to gfx950 only: on gfx942, "high" may use
reduced precision in hipBLASLt (not measured).

A third, adjustable harmless change: `matmul_noise: {ulp: N}` in a config
multiplies the output of every matrix product PyTorch dispatches (mm, bmm,
addmm, baddbmm, linear, matmul, einsum, scaled-dot-product attention) by
(1 + N u z), with u the unit roundoff of the output dtype and z standard
normal from a separate seeded generator (`seed`, default 0), so the model's
own random draws are unchanged. It is loaded through
`matmul_noise/sitecustomize.py` (no OpenFold3 change) and recorded in the
config's env and in `configs/<name>/matmul_noise_report.<pid>.json` (calls
perturbed per op). Products inside custom Triton/HIP kernels are not
perturbed, only the products PyTorch runs. N = 1 moves the trunk by about as
much as `hipblaslt.yml`; the movement grows roughly in proportion to N, so
1, 10 and 100 give a dose-response.

```bash
python3 of3_accuracy_comparison.py run --baseline configs/baseline.yml --candidate configs/harmless_bf16.yml \
  --out-dir runs/calibration ...           # same other options as a normal run
python3 of3_accuracy_comparison.py calibrate --out-dir runs/calibration   # writes calibration.yml
python3 of3_accuracy_comparison.py run ... --calibration runs/calibration/calibration.yml
```

Each category's distribution threshold becomes 2x (`--factor`) the largest
ratio those harmless changes produced, with a minimum of 0.25 (`--min-threshold`);
in practice harmless changes move far less, so the included files use the
minimum, a fixed threshold. The success margin becomes 2x the largest
success-rate change, with a minimum of 5 points. A calibration file must cover
every category being compared; the tool stops otherwise. If a run also contains other
candidates, pick the harmless ones with `--candidates name1,name2`. The file
also records each category's equivalence margin, so one file holds every
number the verdict depends on.

Freeze the file before testing real candidates and do not edit it after
looking at their results.

Calibrate with harmless changes run with the same seeds as the baseline,
since that is how candidates are compared. Running the same code with the same
seeds gives identical results, which is a quick check that the setup works.

### Sensitivity testing

To check how small a real accuracy loss the comparison detects, run changes
that are known to reduce accuracy by graded amounts, next to harmless ones, and
let the tool measure how often each statistic flags them. Runner settings
provide graded damage without code changes: fewer trunk recycles
(`configs/sensitivity/recycles_*.yml`) and fewer diffusion steps
(`configs/sensitivity/steps_*.yml`).

```bash
python3 of3_accuracy_comparison.py run ... --reuse-existing \
  --baseline configs/baseline.yml --candidate configs/harmless_bf16.yml \
  --candidate configs/sensitivity/recycles_2.yml --candidate configs/sensitivity/steps_50.yml ...
python3 of3_accuracy_comparison.py sensitivity --out-dir runs/sensitivity --bundle bundles/FB-mini \
  --baseline baseline --harmless harmless_bf16 --damaged recycles_2,steps_50,... \
  --calibration calibration.yml
```

`--reuse-existing` skips configs whose earlier run in `--out-dir` finished
(their job wrote `configs/<name>/DONE`). The
`sensitivity` command computes every statistic on all seeds and on every
3-seed subset, and writes `sensitivity.md` (detection rate by size of the true
change, and false alarms on the harmless changes), `sensitivity.csv`,
`sensitivity_detail.csv` and `plots/sensitivity.png`.

## Scoring and analysis for other models

Scoring and analysis do not depend on OpenFold3. Their inputs:

- A prediction manifest (`accuracy_ab/schemas.py`): one CSV row per structure
  with category, target, seed, sample, predicted and reference structure paths,
  the interfaces to score, the model's ranking score, and a failure reason for
  structures that could not be predicted. A model adapter writes it from the
  model's output folder; `accuracy_ab/adapters/of3.py` is the OpenFold3 one.
- A category file (`accuracy_ab/categories/foldbench.yml`).

`accuracy_ab.score.score(manifest, categories, work_dir, settings)` returns the
score table of one arm; `accuracy_ab.analyze.analyze_arms` compares arms'
score tables and `accuracy_ab.report.report` writes `report.md` and the CSVs.
`compare_predictions.py` accepts manifests as well as OpenFold3 prediction
folders.

## Known limitations

- Antibody-antigen interfaces are scored with OpenStructure's DockQ (as the
  benchmarking repo does for FoldBench protein-protein), not with the repo's
  `evaluate_abag.py`, which needs preprocessed ground truth that bundles don't
  include.
- The scoring scripts parse target, seed and sample from file names, so each
  structure is linked into their input folders under a name derived from its
  target (`score.safe_id`); query names containing "_" score correctly.
- Scores depend on the OpenStructure version; baseline and candidate are always scored
  with the same one, but numbers are not directly comparable with results
  produced by a different version.
- FB-mini has 2-6 targets per category, so it is a screen only: it can show a
  large loss (WORSE) but can never PASS a category. Use full FoldBench (or
  another set with at least 10 targets per category) for an actual verdict.
- Only the FoldBench categories are defined. Other bundles in
  `prepared_benchmarks/` (e.g. Runs N' Poses, the GDM antibody sets) need a
  category file that maps their categories to a scorer first.
