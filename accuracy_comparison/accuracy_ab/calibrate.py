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

"""Calibration: per-category thresholds from analyses of changes known not to affect accuracy."""

import time
from pathlib import Path

import pandas as pd
import yaml

from accuracy_ab.categories import Categories


def calibrate(args, categories: Categories) -> int:
    """
    Derive per-category thresholds from comparisons of changes known not to affect
    accuracy (e.g. a kernel toggle or a precision variant), run with the same seeds
    as the baseline: a change may move results by at most `factor` times the
    largest shift those harmless changes caused. args.out_dir holds the analysis
    (summary.csv, success.csv).
    """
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
    for cat, category in sorted(categories.items()):
        rows = summary[(summary["category"] == cat) & (summary["metric"] == category.primary)]
        if rows.empty:
            continue
        observed = float(rows["ratio"].max())
        entry = {"observed_ratio": round(observed, 4),
                 "ratio_threshold": round(max(args.factor * observed, args.min_threshold), 4),
                 "equivalence_margin": category.equivalence_margin}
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

