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

"""Category definitions (how each benchmark category is scored and judged) and calibration files."""

import dataclasses
import operator
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

OST_PP = "ost_protein_protein"   # run_ost.py mode protein_protein
OST_PL = "ost_protein_ligand"    # run_ost.py mode protein_ligand
DOCKQ = "dockq_nucleic"          # foldbench_dockq/run_DockQ.py
SCORERS = (OST_PP, OST_PL, DOCKQ)
# Primary metrics each scorer supports. The statistics assume a higher-is-better score in
# [0, 1]; dockq and lddt_pli are per interface (or ligand), lddt_score per structure.
SCORER_PRIMARIES = {OST_PP: ("lddt_score", "dockq"), OST_PL: ("lddt_pli",), DOCKQ: ("dockq",)}

DEFAULT_CATEGORY_FILE = Path(__file__).resolve().parent / "categories" / "foldbench.yml"

_OPS: dict[str, Callable[[float, float], bool]] = {">=": operator.ge, "<": operator.lt}
_CATEGORY_KEYS = {"scorer", "primary", "extra", "success", "equivalence_margin", "success_margin",
                  "ratio_threshold", "min_targets"}
_DEFAULT_KEYS = {"ratio_threshold", "success_margin", "min_targets", "equivalence_margin"}
# Calibration files may set these per category; other keys in them are informational.
_CALIBRATED_KEYS = ("ratio_threshold", "success_margin", "equivalence_margin")


@dataclass(frozen=True)
class SuccessRule:
    """A structure succeeds when `metric <op> cutoff` holds, e.g. DockQ >= 0.23."""
    label: str
    metric: str
    op: str
    cutoff: float

    def ok(self, value: float) -> bool:
        return _OPS[self.op](value, self.cutoff)


@dataclass(frozen=True)
class CategoryDef:
    """How one category is scored (scorer) and judged (metrics, rules, margins)."""
    name: str
    scorer: str
    primary: str
    extra: tuple[str, ...]
    success_rules: tuple[SuccessRule, ...]
    equivalence_margin: float
    success_margin: float
    ratio_threshold: float
    min_targets: int

    @property
    def metrics(self) -> list[str]:
        return [self.primary, *self.extra]

    @property
    def interface_units(self) -> bool:
        """Whether the primary metric is per interface (or ligand), not per structure."""
        return self.primary in ("dockq", "lddt_pli")


Categories = dict[str, CategoryDef]


def _rule(raw: dict, where: str) -> SuccessRule:
    if set(raw) != {"label", "metric", "op", "cutoff"}:
        raise ValueError(f"{where}: a success rule needs exactly label, metric, op, cutoff; got {sorted(raw)}")
    if raw["op"] not in _OPS:
        raise ValueError(f"{where}: op must be one of {sorted(_OPS)}, got {raw['op']!r}")
    return SuccessRule(str(raw["label"]), str(raw["metric"]), raw["op"], float(raw["cutoff"]))


def _category(name: str, raw: dict, defaults: dict, path: Path) -> CategoryDef:
    where = f"{path}: category {name}"
    unknown = set(raw) - _CATEGORY_KEYS
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    merged = {**defaults, **raw}
    missing = {"scorer", "primary", "equivalence_margin", "success_margin", "ratio_threshold",
               "min_targets"} - set(merged)
    if missing:
        raise ValueError(f"{where}: missing {sorted(missing)} (and no default)")
    if merged["scorer"] not in SCORERS:
        raise ValueError(f"{where}: scorer must be one of {SCORERS}, got {merged['scorer']!r}")
    if merged["primary"] not in SCORER_PRIMARIES[merged["scorer"]]:
        raise ValueError(f"{where}: primary metric of {merged['scorer']} must be one of "
                         f"{SCORER_PRIMARIES[merged['scorer']]}, got {merged['primary']!r}")
    return CategoryDef(
        name=name, scorer=merged["scorer"], primary=merged["primary"], extra=tuple(merged.get("extra") or ()),
        success_rules=tuple(_rule(r, where) for r in merged.get("success") or ()),
        equivalence_margin=float(merged["equivalence_margin"]), success_margin=float(merged["success_margin"]),
        ratio_threshold=float(merged["ratio_threshold"]), min_targets=int(merged["min_targets"]))


def load_categories(path: Path = DEFAULT_CATEGORY_FILE) -> Categories:
    """Reads a category definition file (see categories/foldbench.yml)."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or raw.get("version") != 1 or not raw.get("categories"):
        raise ValueError(f"{path}: not a version 1 category file with a 'categories' section")
    defaults = raw.get("defaults") or {}
    unknown = set(defaults) - _DEFAULT_KEYS
    if unknown:
        raise ValueError(f"{path}: unknown defaults {sorted(unknown)}")
    return {name: _category(name, c, defaults, Path(path)) for name, c in raw["categories"].items()}


def write_categories(categories: Categories, path: Path) -> None:
    """Writes categories in the format load_categories reads (every key explicit, no defaults)."""
    out = {}
    for c in categories.values():
        out[c.name] = {"scorer": c.scorer, "primary": c.primary, "extra": list(c.extra),
                       "success": [dataclasses.asdict(r) for r in c.success_rules],
                       "equivalence_margin": c.equivalence_margin, "success_margin": c.success_margin,
                       "ratio_threshold": c.ratio_threshold, "min_targets": c.min_targets}
    Path(path).write_text(yaml.safe_dump({"version": 1, "categories": out}, sort_keys=False))


def with_overrides(categories: Categories, ratio_threshold: float | None = None,
                   success_margin: float | None = None) -> Categories:
    """The same categories with the given values replacing every category's own."""
    changes = {k: v for k, v in (("ratio_threshold", ratio_threshold), ("success_margin", success_margin))
               if v is not None}
    return {n: dataclasses.replace(c, **changes) for n, c in categories.items()}


def load_calibration(path: Path) -> dict[str, dict]:
    """The per-category entries of a calibration file written by `calibrate`."""
    return (yaml.safe_load(Path(path).read_text()) or {}).get("categories", {})


def check_calibration(calib: dict, path, categories) -> None:
    """A calibration file must cover every category being compared (no silent defaults)."""
    if not path:
        return
    missing = sorted(c for c in categories if c not in calib)
    if missing:
        raise SystemExit(f"[calibration] {path} has no entry for: {', '.join(missing)}. "
                         "Use a calibration file made for this benchmark set, or run without --calibration.")


def with_calibration(categories: Categories, calib: dict[str, dict]) -> Categories:
    """Categories with the thresholds and margins of a calibration file applied."""
    unknown = sorted(set(calib) - set(categories))
    if unknown:
        raise ValueError(f"calibration has categories that are not defined: {unknown}")
    out = dict(categories)
    for name, entry in calib.items():
        out[name] = dataclasses.replace(categories[name], **{k: entry[k] for k in _CALIBRATED_KEYS if k in entry})
    return out
