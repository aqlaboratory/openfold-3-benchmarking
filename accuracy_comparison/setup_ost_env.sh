#!/usr/bin/env bash
# One-time setup of the scoring environment used by of3_accuracy_comparison.py.
#
# Installs, under INSTALL_ROOT:
#   - Miniforge (conda), unless one already exists there
#   - an "ost" conda env with OpenStructure plus the Python packages the
#     openfold-3-benchmarking scoring scripts need
#
# It does not install OpenFold3 itself; use the OpenFold3 install docs for that.
#
# Usage:
#   bash setup_ost_env.sh /path/with/space/for/conda
#
# Pick a location with a few GB free (on clusters, usually project or scratch
# storage rather than a small home directory).

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash $0 INSTALL_ROOT" >&2
  exit 2
fi

INSTALL_ROOT="$1"
CONDA_ROOT="${INSTALL_ROOT}/conda"
ENV_NAME="ost"

echo "Installing into ${CONDA_ROOT} (env: ${ENV_NAME})"
mkdir -p "${INSTALL_ROOT}"

if [[ ! -x "${CONDA_ROOT}/bin/conda" ]]; then
  installer="$(mktemp /tmp/miniforge_installer.XXXXXX.sh)"
  curl -fsSL -o "${installer}" \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  bash "${installer}" -b -p "${CONDA_ROOT}"
  rm -f "${installer}"
fi

source "${CONDA_ROOT}/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -y -n "${ENV_NAME}" -c conda-forge -c bioconda \
    python=3.11 openstructure pandas scipy seaborn matplotlib pyyaml
fi

conda activate "${ENV_NAME}"
pip install --quiet click pydantic tqdm

python3 -c "import pandas, scipy, yaml, click, pydantic, tqdm" && echo "python deps OK"
ost compare-structures --help >/dev/null 2>&1 && echo "ost OK ($(conda list openstructure | awk '/openstructure/{print $2}'))"

cat <<EOF

Done. Pass this to of3_accuracy_comparison.py:
  --conda-sh ${CONDA_ROOT}/etc/profile.d/conda.sh --ost-env ${ENV_NAME}
EOF
