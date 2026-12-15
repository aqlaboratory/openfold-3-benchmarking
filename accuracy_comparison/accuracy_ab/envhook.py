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

"""Running a command inside another software environment (OpenStructure, the DockQ Python)."""

import shlex
from dataclasses import dataclass


@dataclass(frozen=True)
class EnvHook:
    """
    A command prefix that runs its arguments inside an environment, e.g. "" (the
    current one), "conda run -n ost", "apptainer exec ost.sif" or "docker exec ost".
    Paths passed to the command must be valid inside that environment.
    """
    prefix: tuple[str, ...] = ()

    @classmethod
    def parse(cls, spec: str) -> "EnvHook":
        return cls(tuple(shlex.split(spec)))

    @classmethod
    def conda(cls, conda_sh: str, env: str) -> "EnvHook":
        """Activates a conda env from conda.sh, then runs the command."""
        script = f'source {shlex.quote(conda_sh)} && conda activate {shlex.quote(env)} && exec "$@"'
        return cls(("bash", "-c", script, "bash"))

    def command(self, *args: str) -> list[str]:
        return [*self.prefix, *args]

    def __str__(self) -> str:
        return shlex.join(self.prefix) or "<current environment>"
