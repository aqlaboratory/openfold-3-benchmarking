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

"""report.md and the CSV tables of an analysis (see analyze.analyze_arms)."""

from pathlib import Path

import pandas as pd

from accuracy_ab.analyze import MAX_UNPREDICTED_FRACTION, MIN_TARGETS, PASSING_OUTCOMES, overall_outcome
from accuracy_ab.stats import MAX_UNSCORED_FRACTION


def report(out_dir: Path, comparisons: list, threshold: float) -> bool:
    lines = ["# OpenFold3 statistical accuracy comparison", ""]
    all_rows, all_units, all_succ, all_paired, all_rel, overall = [], [], [], [], [], True
    for comp in comparisons:
        lines += [f"## {comp['candidate']} vs {comp['baseline']}", ""]
        summary_lines, w1_lines, outcomes = [], [], []
        missing_lines, succ_lines = [], []
        paired_lines, rel_lines, cov_lines, sig_loss = [], [], [], []
        for cat, result in sorted(comp["results"].items()):
            rows, units, primary, missing, succ, thr, paired, rel, verdict, reason = result
            tag = {"candidate": comp["candidate"], "baseline": comp["baseline"], "category": cat}
            all_rows += [{**tag, **r} for r in rows]
            all_units += [{**tag, **u} for u in units]
            all_succ += [{**tag, **x} for x in succ]
            if missing:
                missing_lines.append(f"| {cat} | {', '.join(missing)} |")
            for x in succ:
                succ_lines.append(f"| {cat} | {x['rule']} | {x['n_targets']} | {x['cand_rate']:.1%} | {x['base_rate']:.1%} | "
                                  f"{x['diff']:+.1%} [{x['lo']:+.1%}, {x['hi']:+.1%}] | -{x['margin']:.0%} | **{x['verdict']}** |")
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
                   and u["flagged"] and u["metric"] == comp["results"][u["category"]].primary]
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

