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

"""Run OpenStructure's compare-structures action without rounding its scores.

The action rounds every score it writes (lDDT, TM-score, RMSD, DockQ, GDT, ...)
to 3 decimals, and OpenStructure's DockQ implementation also rounds DockQ,
iRMSD and LRMSD before the action sees them, which hides differences smaller
than 0.0005. This runs the installed action unchanged except that both
roundings are disabled. Usage, with the same arguments as
`ost compare-structures`:

    ost ost_compare_structures_unrounded.py -m model.cif -r ref.cif ...

With the extra flag --drmsd (requires --lddt and --lddt-no-stereochecks), it
also writes "drmsd": OpenStructure's distance RMSD (lDDTScorer.DRMSD: RMS of
the changes of all interatomic distances within lDDT's 15 A inclusion radius,
superposition-free, differences capped at 5 A), under the same chain mapping
and residue alignment as the lDDT.
"""

import inspect
import math
import os
import sys
import types

from ost.mol.alg import dockq, scoring

ACTION = os.path.join(os.environ["OST_EXEC_DIR"], "ost-compare-structures")


def _unrounded_or_none(num, decimals=3):
    """The action's _RoundOrNone without the rounding: None for missing/NaN/inf."""
    if num is None or math.isnan(num) or math.isinf(num):
        return None
    return num


def _no_round(number, ndigits=None):
    return number


class _RecordingScorer(scoring.Scorer):
    """scoring.Scorer that keeps a reference to each instance, for the dRMSD."""
    instances = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _RecordingScorer.instances.append(self)


def _drmsd(scorer) -> float | None:
    """DRMSD under the mapping and alignments the action's lDDT uses (Scorer._compute_lddt)."""
    alns = {aln.GetSequence(1).name: aln for aln in scorer.aln}
    chain_mapping = {mdl: trg for mdl, trg in scorer.mapping.GetFlatMapping(mdl_as_key=True).items()
                     if mdl in alns}
    return scorer.lddt_scorer.DRMSD(scorer.model, chain_mapping=chain_mapping, residue_mapping=alns,
                                    check_resnames=False)[0]


def _with_drmsd(process):
    def wrapped(*args, **kwargs):
        out = process(*args, **kwargs)
        if len(_RecordingScorer.instances) != 1:
            raise RuntimeError(f"expected one Scorer, got {len(_RecordingScorer.instances)}")
        out["drmsd"] = _drmsd(_RecordingScorer.instances[0])
        return out
    return wrapped


def main():
    drmsd = "--drmsd" in sys.argv
    argv = [a for a in sys.argv[1:] if a != "--drmsd"]
    if drmsd and not {"--lddt", "--lddt-no-stereochecks"} <= set(argv):
        raise SystemExit("--drmsd needs --lddt and --lddt-no-stereochecks (the lDDT scorer it reuses)")
    # DockQ() returns round(..., 3) for DockQ, iRMSD and LRMSD; a module-level
    # `round` shadows the builtin for the functions defined in that module.
    if "round(" not in inspect.getsource(dockq):
        raise RuntimeError(f"{dockq.__file__} no longer calls round(); check this patch is still needed")
    dockq.round = _no_round
    with open(ACTION) as f:
        code = compile(f.read(), ACTION, "exec")
    # `ost` runs scripts in a namespace preloaded with OpenStructure names
    # (e.g. LogScript), which the action uses without importing.
    action_globals = {**globals(), "__name__": "ost_compare_structures", "__file__": ACTION}
    exec(code, action_globals)
    for name in ("_RoundOrNone", "_Main", "_Process", "scoring"):
        if name not in action_globals:
            raise RuntimeError(f"{ACTION} has no {name}; this OpenStructure version is not supported")
    action_globals["_RoundOrNone"] = _unrounded_or_none
    if drmsd:
        action_globals["scoring"] = types.SimpleNamespace(**{**vars(scoring), "Scorer": _RecordingScorer})
        action_globals["_Process"] = _with_drmsd(action_globals["_Process"])
    sys.argv = [ACTION, *argv]
    action_globals["_Main"]()


if __name__ == "__main__":
    main()
