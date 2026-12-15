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
Metadata of a prepared benchmark bundle (s3://openfold3-data/benchmarking/prepared_benchmarks/):
selection.csv (category, query), metadata.csv (listed interfaces) and references/.
Model-agnostic: any model's adapter can use it to fill a prediction manifest.
"""

from pathlib import Path

import pandas as pd


def bundle_selection(bundle: Path) -> list[tuple[str, str]]:
    """(category, query) rows of selection.csv. A query can be listed in several categories."""
    lines = (bundle / "selection.csv").read_text().splitlines()[1:]
    return [(cat, q) for cat, q in (line.split(",") for line in lines if line.strip())]


def bundle_target_counts(bundle: Path) -> dict[str, int]:
    """Targets per category in the bundle's selection.csv."""
    out: dict[str, int] = {}
    for cat, _ in bundle_selection(bundle):
        out[cat] = out.get(cat, 0) + 1
    return out


def bundle_interfaces(bundle: Path) -> dict[tuple[str, str], str]:
    """
    {(category, QUERY): "c1,c2;c3,c4"} for the interfaces of interest listed in
    metadata.csv (query upper case), in the manifest's interfaces format. Empty if
    the bundle has no metadata.csv.
    """
    path = bundle / "metadata.csv"
    if not path.exists():
        return {}
    meta = pd.read_csv(path, dtype=str, keep_default_na=False)
    out: dict[tuple[str, str], list[str]] = {}
    for r in meta.itertuples():
        c1, c2 = getattr(r, "interface_chain_1", ""), getattr(r, "interface_chain_2", "")
        if not c1 or not c2:
            continue
        out.setdefault((r.group, r.query.upper()), []).append(f"{c1},{c2}")
    return {k: ";".join(v) for k, v in out.items()}


def bundle_reference(bundle: Path, query: str) -> Path:
    """The reference structure of a query: references/<query>.cif or <query>-<suffix>.cif (lower case)."""
    q = query.lower()
    hits = sorted(p for p in (bundle / "references").glob(f"{q}*.cif") if p.stem == q or p.stem.startswith(f"{q}-"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one reference for {query} in {bundle}/references, found "
                                f"{[h.name for h in hits]}")
    return hits[0]
