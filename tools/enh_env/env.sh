# Source this file (do not execute): environment for the oxDNA-ENH builds on ASU phx.
#   source tools/enh_env/env.sh [cpu|cuda|mpi]      (default: cpu)
# Must be sourced on a COMPUTE node (never run builds or tests on the phx login nodes).
#
# Variants (each has its own install prefix $ENH_ROOT/install/<variant>/):
#   cpu  : CPU only, oxpy.                        bin/oxDNA, bin/DNAnalysis, bin/confGenerator, python/oxpy
#   cuda : CUDA (mixed precision) + oxpy.         same names; needs a GPU node to run the CUDA backend
#   (set ENH_LANE=<lane> before sourcing to use the build of a lane branch, see lane_build_test.sh)
#   mpi  : CPU + MPI (PT_VMMC, oxpy+mpi4py REMD). bin/oxDNA_mpi, bin/DNAnalysis, bin/confGenerator, python/oxpy
# After sourcing: $OXDNA_BIN (main executable), $OXDNA_PREFIX, python3 = private env with numpy/scipy/oat/mpi4py,
# and PYTHONPATH contains the matching oxpy (import oxpy works).

ENH_VARIANT="${1:-cpu}"
export ENH_ROOT="${ENH_ROOT:-/scratch/$USER/oxdna_enh}"
export ENH_PYENV="$ENH_ROOT/pyenv"
# ENH_LANE (optional): use the build of a lane branch (install/lanes/<lane>/<variant>) instead of master
if [ -n "${ENH_LANE:-}" ]; then export OXDNA_PREFIX="$ENH_ROOT/install/lanes/$ENH_LANE/$ENH_VARIANT"
else export OXDNA_PREFIX="$ENH_ROOT/install/$ENH_VARIANT"; fi

if [ -f /etc/profile.d/modules.sh ]; then . /etc/profile.d/modules.sh; fi
module purge >/dev/null 2>&1
case "$ENH_VARIANT" in
  cpu)  module load gcc-12.3.0-vw cmake-3.30.0-z5 ;;
  cuda) module load gcc-12.3.0-vw cmake-3.30.0-z5 cuda-12.6.1-o3 ;;
  mpi)  module load openmpi/4.1.7 cmake-3.30.0-z5 ;;   # openmpi/4.1.7 pulls gcc-12.3.0-vw
  *) echo "env.sh: unknown variant '$ENH_VARIANT' (cpu|cuda|mpi)" >&2; return 1 ;;
esac
# the compiler the MPI wrappers must use (the HPC-X wrapper default is another gcc)
export OMPI_CC=gcc OMPI_CXX=g++

# private python (3.12) first on PATH; oxpy of this variant first on PYTHONPATH
export PATH="$ENH_PYENV/bin:$OXDNA_PREFIX/bin:$PATH"
export PYTHONPATH="$OXDNA_PREFIX/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$OXDNA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1          # never pick up ~/.local packages
case "$ENH_VARIANT" in
  mpi) export OXDNA_BIN="$OXDNA_PREFIX/bin/oxDNA_mpi" ;;
  *)   export OXDNA_BIN="$OXDNA_PREFIX/bin/oxDNA" ;;
esac
export ENH_VARIANT
