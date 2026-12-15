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
Enables matmul_noise at interpreter start when OF3_MATMUL_NOISE_ULP is set
(this directory goes first on PYTHONPATH; see matmul_noise.py), then runs the
sitecustomize this one shadows, if any.
"""

import importlib.util
import os
import sys


def _enable() -> None:
    if not float(os.environ.get("OF3_MATMUL_NOISE_ULP") or 0):
        return
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        # Helper processes in other environments (e.g. scoring) have no torch to perturb.
        return
    import matmul_noise
    matmul_noise.enable_from_env()


def _run_shadowed_sitecustomize() -> None:
    """
    Runs the next sitecustomize on sys.path that has not run yet. The registry is shared
    with other sitecustomize files that chain the same way, so a chain of them ends.
    """
    done = sys.__dict__.setdefault("_of3_sitecustomize_done", set())
    for entry in sys.path:
        path = os.path.abspath(os.path.join(entry or ".", "sitecustomize.py"))
        if path in done or not os.path.isfile(path):
            continue
        spec = importlib.util.spec_from_file_location(f"_shadowed_sitecustomize_{len(done)}", path)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
        return


_SELF = os.path.abspath(__file__)
if _SELF not in sys.__dict__.setdefault("_of3_sitecustomize_done", set()):
    sys._of3_sitecustomize_done.add(_SELF)
    _enable()
    _run_shadowed_sitecustomize()
