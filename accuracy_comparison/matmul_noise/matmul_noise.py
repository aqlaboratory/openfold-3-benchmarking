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
Rounding-level noise on the outputs of PyTorch matrix products, as a harmless
change for calibrating accuracy comparisons.

A TorchDispatchMode multiplies the output of each intercepted aten op by
(1 + eps * N(0, 1)), with eps = ULP * the unit roundoff of the output dtype
(2**-24 for fp32, 2**-8 for bf16). The noise comes from its own seeded
generator, so the model's random draws are unchanged.

Intercepted by default (OPS=matmul): mm, bmm, addmm, baddbmm, addbmm, addmm
variants, mv, dot, matmul, linear, einsum and the scaled-dot-product-attention
ops. Depending on autograd and inference mode, PyTorch dispatches either a
composite op (e.g. linear) or what it decomposes into (e.g. addmm); either way
each product is perturbed once, because ops called while handling an op are
not intercepted again. Custom kernels that bypass the dispatcher (Triton, HIP,
cuEquivariance) are not perturbed inside; the ops around them are.

Results whose values are all integers are left alone: these are index or count
computations written as products (OF3 computes per-token atom indices as a
one-hot einsum followed by .long()), where noise would change discrete
choices rather than round differently.

Configured by environment variables (see enable_from_env):
  OF3_MATMUL_NOISE_ULP    noise size in units of roundoff; unset or 0 = off
  OF3_MATMUL_NOISE_SEED   seed of the noise generator (default 0)
  OF3_MATMUL_NOISE_OPS    "matmul" (default) or a comma-separated list of aten
                          op names, e.g. "mm,bmm,addmm"
  OF3_MATMUL_NOISE_REPORT path of a JSON file written at exit with the settings
                          and the number of perturbed calls per op
"""

import atexit
import json
import os
import sys
from collections import Counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode

aten = torch.ops.aten

MATMUL_OPS = (
    "mm", "bmm", "addmm", "baddbmm", "addbmm", "addmv", "mv", "dot", "matmul", "linear", "einsum",
    "_addmm_activation", "scaled_dot_product_attention", "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_flash_attention", "_scaled_dot_product_cudnn_attention",
    "_scaled_dot_product_attention_math",
)


def unit_roundoff(dtype: torch.dtype) -> float:
    return torch.finfo(dtype).eps / 2


class MatmulNoiseMode(TorchDispatchMode):
    def __init__(self, ulp: float, seed: int, ops: tuple[str, ...]):
        super().__init__()
        self.ulp = ulp
        self.seed = seed
        self.ops = {getattr(aten, name) for name in ops}
        self.generators: dict[torch.device, torch.Generator] = {}
        self.counts: Counter = Counter()

    def _generator(self, device: torch.device) -> torch.Generator:
        if device not in self.generators:
            self.generators[device] = torch.Generator(device=device).manual_seed(self.seed)
        return self.generators[device]

    def _perturb(self, t: torch.Tensor, in_place: bool) -> torch.Tensor:
        eps = self.ulp * unit_roundoff(t.dtype)
        noise = torch.randn(t.shape, generator=self._generator(t.device), device=t.device, dtype=torch.float32)
        factor = (1.0 + eps * noise).to(t.dtype)
        return t.mul_(factor) if in_place else t * factor

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func.overloadpacket not in self.ops:
            return out
        # Attention ops return (output, logsumexp, ...): only the output is a product.
        t = out[0] if isinstance(out, tuple) else out
        # CPU products are data preprocessing (e.g. in DataLoader workers), not the model.
        if not t.is_floating_point() or t.numel() == 0 or t.device.type == "cpu":
            return out
        # All-integer results are index or count computations done as products (e.g. a one-hot
        # times an index table, then .long()); noise would change which index is used.
        if torch.equal(t, t.round()):
            self.counts[f"{func.overloadpacket.__name__} {t.dtype} integer-valued, skipped"] += 1
            return out
        self.counts[f"{func.overloadpacket.__name__} {t.dtype}"] += 1
        t = self._perturb(t, in_place=func._schema.is_mutable)
        return (t, *out[1:]) if isinstance(out, tuple) else t

    def report(self) -> dict:
        return {"ulp": self.ulp, "seed": self.seed, "ops": sorted(op.__name__ for op in self.ops),
                "calls": dict(self.counts)}


def enable_from_env() -> MatmulNoiseMode | None:
    """Enters the mode for the rest of this thread if OF3_MATMUL_NOISE_ULP is set and nonzero."""
    ulp = float(os.environ.get("OF3_MATMUL_NOISE_ULP") or 0)
    if ulp == 0:
        return None
    seed = int(os.environ.get("OF3_MATMUL_NOISE_SEED", "0"))
    ops_spec = os.environ.get("OF3_MATMUL_NOISE_OPS", "matmul")
    ops = MATMUL_OPS if ops_spec == "matmul" else tuple(o.strip() for o in ops_spec.split(",") if o.strip())
    mode = MatmulNoiseMode(ulp, seed, ops)
    mode.__enter__()
    print(f"[matmul_noise] active in pid {os.getpid()}: {ulp:g} ulp, seed {seed}, ops {ops_spec}",
          file=sys.stderr, flush=True)
    report = os.environ.get("OF3_MATMUL_NOISE_REPORT")
    if report:
        atexit.register(_write_report, mode, report)
    return mode


def _write_report(mode: MatmulNoiseMode, path: str) -> None:
    with open(f"{path}.{os.getpid()}.json", "w") as f:
        json.dump(mode.report(), f, indent=1)
