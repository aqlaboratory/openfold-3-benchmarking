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
OpenFold3 adapter: an OpenFold3 predictions directory to a prediction manifest.

Layout: <pred_root>/<category>/<target>/seed_<s>/<target>_seed_<s>_sample_<n>_model.cif,
with <target>_seed_<s>_sample_<n>_confidences_aggregated.json next to each model.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path

from accuracy_ab.schemas import PredictionRecord

_MODEL_FILE = re.compile(r"^(?P<target>.*)_seed_(?P<seed>\d+)_sample_(?P<sample>\d+)_model\.cif$")

StructureId = tuple[str, str, int, int]   # (category, target, seed, sample)


def find_predictions(pred_root: Path) -> dict[StructureId, Path]:
    """Every model file under pred_root."""
    found = {}
    for path in pred_root.glob("*/*/seed_*/*_model.cif"):
        m = _MODEL_FILE.match(path.name)
        if m is None:
            raise ValueError(f"unexpected model file name: {path}")
        found[(path.parts[-4], m["target"], int(m["seed"]), int(m["sample"]))] = path
    return found


def _confidences(model: Path) -> dict:
    agg = model.with_name(model.name.replace("_model.cif", "_confidences_aggregated.json"))
    return json.loads(agg.read_text())


def of3_manifest(pred_root: Path, reference_of: Callable[[str], Path] | None = None,
                 interfaces: dict[tuple[str, str], str] | None = None,
                 expected: list[tuple[str, str]] | None = None, seeds: list[int] | None = None,
                 samples: int | None = None,
                 failure_reasons: dict[tuple[str, str], str] | None = None) -> list[PredictionRecord]:
    """
    Manifest of an OpenFold3 predictions directory.

    reference_of: target -> reference structure (None: no references, e.g. for
    comparing predictions with each other). interfaces: {(category, TARGET):
    "c1,c2;..."} with the target in upper case (see bundle.bundle_interfaces).
    expected: (category, target) pairs that should have been predicted for every
    seed and sample 1..samples; those without a model file become prediction
    failures, with the reason from failure_reasons ({(category, TARGET): reason}).
    """
    interfaces = interfaces or {}
    failure_reasons = failure_reasons or {}
    found = find_predictions(pred_root)
    records = []
    for (cat, target, seed, sample), model in sorted(found.items()):
        conf = _confidences(model)
        records.append(PredictionRecord(
            category=cat, target=target, seed=seed, sample=sample, model_path=str(model),
            reference_path=str(reference_of(target)) if reference_of else "",
            interfaces=interfaces.get((cat, target.upper()), ""),
            ranking_score=conf["sample_ranking_score"], ptm=conf["ptm"], iptm=conf.get("iptm"),
        ))
    if expected is not None:
        if seeds is None or samples is None:
            raise ValueError("expected needs seeds and samples")
        for cat, target in expected:
            reason = failure_reasons.get((cat, target.upper()), "not predicted")
            records += [PredictionRecord(category=cat, target=target, seed=seed, sample=sample, model_path="",
                                         reference_path="", interfaces=interfaces.get((cat, target.upper()), ""),
                                         failure=reason)
                        for seed in seeds for sample in range(1, samples + 1)
                        if (cat, target, seed, sample) not in found]
    return records
