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
The two tables shared by every model and every stage.

Prediction manifest (input to scoring; written by a model adapter), one row per
predicted structure, or per structure that could not be predicted:

  category, target, seed, sample   which structure
  model_path                       predicted structure (mmCIF); empty for a prediction failure
  reference_path                   experimental structure (mmCIF)
  interfaces                       interfaces to score, "c1,c2;c3,c4" (empty: all); for
                                   protein-ligand categories the second chain is the ligand
  ranking_score, ptm, iptm         the model's confidences (optional; ranking_score picks the
                                   top-ranked sample)
  failure                          why the structure was not predicted (empty if it was)

Score table (output of scoring, input to analysis), one per arm, long format:

  category, target, unit, seed, sample, metric, value, failure_stage, failure_reason

A unit is what one distribution is computed over: the target for per-structure metrics,
"<target>:<interface>" (or ligand chain) for interface metrics. Rows with a failure_stage
("predict" or "score") have no metric and record a structure that could not be predicted
or scored; every structure of the manifest appears in the score table at least once.
"""

import csv
import math
from dataclasses import dataclass, fields
from pathlib import Path

import pandas as pd

PREDICT = "predict"
SCORE = "score"
FAILURE_STAGES = (PREDICT, SCORE)

SCORE_COLUMNS = ["category", "target", "unit", "seed", "sample", "metric", "value",
                 "failure_stage", "failure_reason"]
SCORE_KEY = ["category", "unit", "seed", "sample", "metric"]
RANKING_METRIC = "ranking_score"


@dataclass(frozen=True)
class PredictionRecord:
    """One row of a prediction manifest; see the module docstring."""
    category: str
    target: str
    seed: int
    sample: int
    model_path: str
    reference_path: str
    interfaces: str = ""
    ranking_score: float | None = None
    ptm: float | None = None
    iptm: float | None = None
    failure: str = ""

    @property
    def key(self) -> tuple[str, int, int]:
        return self.target, self.seed, self.sample

    @property
    def predicted(self) -> bool:
        return not self.failure

    def interface_pairs(self) -> list[tuple[str, str]]:
        pairs = []
        for item in filter(None, self.interfaces.split(";")):
            c1, sep, c2 = item.partition(",")
            if not sep or not c1 or not c2:
                raise ValueError(f"{self.target}: bad interface {item!r} in {self.interfaces!r}")
            pairs.append((c1, c2))
        return pairs


MANIFEST_COLUMNS = [f.name for f in fields(PredictionRecord)]
_OPTIONAL_FLOATS = ("ranking_score", "ptm", "iptm")


def _validate_record(r: PredictionRecord, where: str) -> None:
    if bool(r.model_path) == bool(r.failure):
        raise ValueError(f"{where}: give exactly one of model_path and failure ({r.key})")
    if r.predicted and not r.reference_path:
        raise ValueError(f"{where}: no reference_path ({r.key})")


def _check_unique(records: list[PredictionRecord], where: str) -> None:
    keys = [(r.category, *r.key) for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{where}: duplicate (category, target, seed, sample) in manifest")


def write_manifest(records: list[PredictionRecord], path: Path) -> None:
    _check_unique(records, str(path))
    for r in records:
        _validate_record(r, str(path))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        for r in records:
            w.writerow({k: ("" if v is None else v) for k, v in zip(MANIFEST_COLUMNS, _values(r))})


def _values(r: PredictionRecord) -> list:
    return [getattr(r, c) for c in MANIFEST_COLUMNS]


def read_manifest(path: Path) -> list[PredictionRecord]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != MANIFEST_COLUMNS:
            raise ValueError(f"{path}: manifest columns {reader.fieldnames}, expected {MANIFEST_COLUMNS}")
        records = []
        for i, row in enumerate(reader, 2):
            for k in _OPTIONAL_FLOATS:
                row[k] = float(row[k]) if row[k] != "" else None
            r = PredictionRecord(**{**row, "seed": int(row["seed"]), "sample": int(row["sample"])})
            _validate_record(r, f"{path}:{i}")
            records.append(r)
    _check_unique(records, str(path))
    return records


def failure_row(category: str, target: str, seed: int, sample: int, stage: str, reason: str) -> dict:
    """A score-table row recording a structure that could not be predicted or scored."""
    if stage not in FAILURE_STAGES:
        raise ValueError(f"failure stage must be one of {FAILURE_STAGES}, got {stage!r}")
    return {"category": category, "target": target, "unit": target, "seed": seed, "sample": sample,
            "metric": "", "value": math.nan, "failure_stage": stage, "failure_reason": reason}


def metric_row(category: str, target: str, unit: str, seed: int, sample: int, metric: str,
               value: float | None) -> dict:
    return {"category": category, "target": target, "unit": unit, "seed": seed, "sample": sample,
            "metric": metric, "value": math.nan if value is None else float(value),
            "failure_stage": "", "failure_reason": ""}


def validate_score_table(df: pd.DataFrame, where: str) -> pd.DataFrame:
    """Checks columns, failure stages and uniqueness; returns df with canonical dtypes."""
    if list(df.columns) != SCORE_COLUMNS:
        raise ValueError(f"{where}: score table columns {list(df.columns)}, expected {SCORE_COLUMNS}")
    df = df.astype({"category": str, "target": str, "unit": str, "seed": int, "sample": int, "value": float})
    df = df.assign(metric=df["metric"].fillna("").astype(str),
                   failure_stage=df["failure_stage"].fillna("").astype(str),
                   failure_reason=df["failure_reason"].fillna("").astype(str))
    bad_stage = set(df["failure_stage"]) - {"", *FAILURE_STAGES}
    if bad_stage:
        raise ValueError(f"{where}: unknown failure stages {sorted(bad_stage)}")
    fail = df["failure_stage"] != ""
    if (df.loc[fail, "metric"] != "").any() or (df.loc[~fail, "metric"] == "").any():
        raise ValueError(f"{where}: failure rows must have no metric, and metric rows a metric name")
    dup = df[~fail].duplicated(subset=SCORE_KEY)
    if dup.any():
        raise ValueError(f"{where}: duplicate scores, e.g. {df[~fail][dup].iloc[0].to_dict()}")
    # One outcome per structure: scored (metric rows), or a single failure row.
    structure = ["category", "target", "seed", "sample"]
    n_outcomes = df.groupby(structure)["failure_stage"].nunique()
    n_failures = df[fail].groupby(structure).size().reindex(n_outcomes.index, fill_value=0)
    bad = (n_outcomes > 1) | (n_failures > 1)
    if bad.any():
        raise ValueError(f"{where}: a structure has more than one outcome, e.g. {bad[bad].index[0]}")
    return df


def write_score_table(df: pd.DataFrame, path: Path) -> None:
    df = validate_score_table(df, str(path))
    df.sort_values(["category", "target", "seed", "sample", "unit", "metric"]).to_csv(path, index=False)


def read_score_table(path: Path) -> pd.DataFrame:
    # keep_default_na=False: interface units such as "NA" must not become NaN.
    df = pd.read_csv(path, keep_default_na=False, na_values={"value": [""]},
                     dtype={"category": str, "target": str, "unit": str, "metric": str,
                            "failure_stage": str, "failure_reason": str})
    return validate_score_table(df, str(path))
