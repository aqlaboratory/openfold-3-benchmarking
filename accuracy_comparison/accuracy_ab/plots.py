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
Plots of an analysis. Imported only when plotting, since matplotlib and seaborn are
optional dependencies.
"""

import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

from accuracy_ab.analyze import PASSING_OUTCOMES

matplotlib.use("Agg")

# With many targets, per-target plots show only the units that moved most (largest W1).
PLOT_MAX_UNITS = 40
# Columns of a CategoryTable that are not metrics.
_NOT_METRICS = {"category", "unit", "target", "seed", "sample", "rank_score"}

PLOT_BASELINE = "#257de0"   # categorical slot 1 (blue)
PLOT_CANDIDATE = "#f47230"  # categorical slot 2 (orange)
PLOT_TEXT, PLOT_TEXT2, PLOT_GRID = "#191919", "#666666", "#e6e6e6"


def make_plots(out_dir: Path, base_name: str, tables: dict, comparisons: list, threshold: float,
               png: bool = False) -> None:
    """
    plots/overview.png - per candidate, the category ratios vs the threshold.
    plots/<candidate>_vs_<baseline>.pdf - per category, every unit's score
        distribution (all seeds x samples) for baseline and candidate side by side;
        with png, also each page as plots/<candidate>_vs_<baseline>_<category>.png.
    """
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
            res = comp["results"].get(cat)
            thr = res.threshold if res else threshold
            p = next((r for r in res.rows if r["metric"] == res.primary), None) if res else None
            missing = res.missing if res else []
            ax.plot([thr, thr], [y - 0.3, y + 0.3], color=PLOT_TEXT2, linestyle=(0, (2, 2)), linewidth=1)
            if p is None and not missing:
                ax.text(0.02, y, "no data", va="center", color=PLOT_TEXT2, fontsize=8)
                continue
            ratio = p["ratio"] if p else math.inf
            x = min(ratio, cap) if not math.isnan(ratio) else 0.0
            cat_verdict = res.outcome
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
                res = comp["results"].get(cat)
                rows, unit_rows, missing = (res.rows, res.units, res.missing) if res else ([], [], [])
                thr = res.threshold if res else threshold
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
                verdict = res.outcome if res else "NO DATA"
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
                if png:
                    fig.savefig(plot_dir / f"{cand_name}_vs_{base_name}_{cat}.png", bbox_inches="tight")
                plt.close(fig)
    print(f"[plots] wrote {plot_dir}")


def make_pairplots(out_dir: Path, base_name: str, tables: dict, comparisons: list, png: bool = False) -> None:
    """
    plots/pairplots_<candidate>_vs_<baseline>.pdf - seaborn pairplots of all
    available metrics, baseline vs candidate: one page per category (all targets
    pooled), then one page per target/interface. With png, also each category's
    pooled page as plots/pairplots_<candidate>_vs_<baseline>_<category>.png.
    """
    sns.set_theme(context="notebook", style="ticks")
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=True)

    def one_page(df, metrics, labels, title, pdf, png_path=None):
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
        if png_path:
            g.fig.savefig(png_path, bbox_inches="tight")
        plt.close(g.fig)

    for comp in [c for c in comparisons if c.get("gating", True)]:
        cand_name = comp["candidate"]
        labels = [f"{base_name} (baseline)", cand_name]
        with PdfPages(plot_dir / f"pairplots_{cand_name}_vs_{base_name}.pdf") as pdf:
            for cat in sorted(tables[base_name]):
                base_df, primary, metrics = tables[base_name][cat]
                cand_df = tables.get(cand_name, {}).get(cat, (None,))[0]
                extra = [m for m in base_df.columns if m not in _NOT_METRICS]
                cols = list(dict.fromkeys([*metrics, *extra]))
                parts = [base_df.assign(config=labels[0])]
                if cand_df is not None:
                    parts.append(cand_df.assign(config=labels[1]))
                df = pd.concat(parts, ignore_index=True)
                cols = [c for c in cols if c in df.columns]
                one_page(df, cols, labels, f"{cat.replace('_', ' ')} - all targets: {labels[1]} vs {labels[0]}", pdf,
                         plot_dir / f"pairplots_{cand_name}_vs_{base_name}_{cat}.png" if png else None)
                unit_list = sorted(df["unit"].unique())
                _r = comp["results"].get(cat)
                if len(unit_list) > PLOT_MAX_UNITS and _r:
                    w1 = {r["unit"]: r["wasserstein"] for r in _r[1] if r["metric"] == primary}
                    unit_list = sorted(unit_list, key=lambda u: -w1.get(u, float("inf")))[:PLOT_MAX_UNITS]
                for unit in unit_list:
                    one_page(df[df["unit"] == unit], cols, labels,
                             f"{cat.replace('_', ' ')} - {unit}: {labels[1]} vs {labels[0]}", pdf)
    print(f"[plots] wrote pairplots to {plot_dir}")


def sensitivity_plot(out_dir: Path, df_k: pd.DataFrame, methods: list[tuple[str, str]], subset_size: int) -> None:
    """plots/sensitivity.png: detection rate vs |true shift| / margin, one panel per statistic."""
    plt.rcParams.update({"font.size": 9, "text.color": PLOT_TEXT, "axes.labelcolor": PLOT_TEXT2,
                         "xtick.color": PLOT_TEXT2, "ytick.color": PLOT_TEXT2, "axes.edgecolor": PLOT_GRID,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    fig, axes = plt.subplots(1, len(methods), figsize=(3.0 * len(methods), 3.2), sharey=True)
    x = df_k["size"].abs().clip(lower=0.01, upper=100)
    for ax, (k, lbl) in zip(axes, methods):
        for kind, color in (("harmless", PLOT_CANDIDATE), ("known-bad", PLOT_BASELINE)):
            m = (df_k["kind"] == kind) & ((df_k["size"] >= 0) | (df_k["kind"] == "harmless"))
            ax.scatter(x[m], df_k.loc[m, f"flag_{k}"], s=22, color=color, alpha=0.8,
                       edgecolor="white", linewidth=0.6, label=kind, zorder=3)
        ax.axvline(1.0, color=PLOT_TEXT2, linestyle=(0, (2, 2)), linewidth=1)
        ax.set_xscale("log")
        ax.set_title(lbl, fontsize=9, loc="left")
        ax.set_xlabel("loss / margin (gains not shown)")
        ax.grid(color=PLOT_GRID, linewidth=0.6)
    axes[0].set_ylabel(f"flagged (fraction of {subset_size}-seed subsets)")
    axes[-1].legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("Detection vs size of the change (each point = one candidate x category; dashes = margin)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    (out_dir / "plots").mkdir(exist_ok=True)
    fig.savefig(out_dir / "plots" / "sensitivity.png", bbox_inches="tight")
    plt.close(fig)
