#!/bin/bash
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p general
#SBATCH -q private
#SBATCH -t 0-02:00
#SBATCH -c 8
#SBATCH --mem=16GB
#SBATCH -J enh_pyenv
#SBATCH -o /scratch/%u/oxdna_enh/logs/pyenv_%j.out
# Private python 3.12 environment (conda-forge via the cluster 'mamba' module) with python headers, numpy/scipy,
# oxDNA_analysis_tools (oat, from the same source tree) and mpi4py (built against openmpi/4.1.7).
# Idempotent. Submit:  sbatch setup_phx_pyenv.sh      (restartable: delete $ENH_ROOT/pyenv to rebuild)
set -euo pipefail
export ENH_ROOT=/scratch/$USER/oxdna_enh
ENV="$ENH_ROOT/pyenv"
SRC="$ENH_ROOT/src/oxDNA"
mkdir -p "$ENH_ROOT/logs"
. /etc/profile.d/modules.sh
module purge
if [ ! -x "$ENV/bin/python" ]; then
  module load mamba/latest
  export MAMBA_ROOT_PREFIX="$ENH_ROOT/mamba_root" CONDA_PKGS_DIRS="$ENH_ROOT/conda_pkgs"
  mamba create -y -p "$ENV" -c conda-forge --override-channels python=3.12 pip numpy scipy matplotlib scikit-learn \
        pytest tqdm cython setuptools wheel zstandard
  module purge
fi
export PYTHONNOUSERSITE=1
export PATH="$ENV/bin:$PATH"
python --version
module load openmpi/4.1.7
export OMPI_CC=gcc OMPI_CXX=g++ MPICC=mpicc
python -m pip install --no-cache-dir mpi4py
# oat: compiled extension (Cython) with the gcc of the loaded module; dependencies are already in the env
python -m pip install --no-cache-dir --no-deps --no-build-isolation "$SRC/analysis"
python - <<'PY'
import sys, numpy, scipy, mpi4py, importlib.metadata as m
print(sys.version); print("numpy", numpy.__version__, "scipy", scipy.__version__, "mpi4py", mpi4py.__version__)
print("oat", m.version("oxDNA_analysis_tools"))
PY
python -c "import sysconfig;print(sysconfig.get_paths()['include'])"
ls "$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])")/patchlevel.h"
echo PYENV_OK
