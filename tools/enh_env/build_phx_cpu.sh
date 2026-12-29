#!/bin/bash
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p general
#SBATCH -q private
#SBATCH -t 0-01:30
#SBATCH -c 16
#SBATCH --mem=32GB
#SBATCH -J enh_build_cpu
#SBATCH -o /scratch/%u/oxdna_enh/logs/build_cpu_%j.out
# CPU build of oxDNA (master f36f1f3a) with oxpy, on a phx compute node. Restartable: REBUILD=1 wipes the build dir.
# Submit:  sbatch build_phx_cpu.sh        Output: $ENH_ROOT/install/cpu/{bin,python}
# NATIVE_COMPILATION=OFF: no -march=native, so the binaries run on every phx node type (build node != run node).
set -euo pipefail
export ENH_ROOT=/scratch/$USER/oxdna_enh
. "$ENH_ROOT/tools/env.sh" cpu
SRC="$ENH_ROOT/src/oxDNA"; B="$ENH_ROOT/build/cpu"; J="${SLURM_CPUS_PER_TASK:-8}"
if [ -n "${ENH_LANE:-}" ]; then SRC="$ENH_ROOT/src_lanes/$ENH_LANE"; B="$ENH_ROOT/build/lanes/$ENH_LANE/cpu"; fi
[ "${REBUILD:-0}" = 1 ] && rm -rf "$B"
mkdir -p "$B" "$OXDNA_PREFIX/bin" "$OXDNA_PREFIX/python"
echo "host $(hostname) commit $(cat $SRC/COMMIT) python $(which python) $(python --version) gcc $(gcc -dumpfullversion) cmake $(cmake --version | head -1)"
cmake -S "$SRC" -B "$B" -DPython=ON -DOxpyVersionOverride=OFF -DNATIVE_COMPILATION=OFF -DCMAKE_BUILD_TYPE=Release \
      -DCUDA=OFF -DMPI=OFF -DZSTD_ENABLED=OFF 2>&1 | tail -25
nice -n 10 cmake --build "$B" -j "$J" 2>&1 | tail -15
# stage the executables and the oxpy package (no `make install`: that would pip-install into the env)
find "$B/bin" -maxdepth 1 -type f -perm -u+x -exec cp -f {} "$OXDNA_PREFIX/bin/" \;   # every executable, incl. new lane targets
rm -rf "$OXDNA_PREFIX/python/oxpy"; cp -r "$B/python/oxpy" "$OXDNA_PREFIX/python/oxpy"
cp -f "$SRC/COMMIT" "$OXDNA_PREFIX/COMMIT"
python -c "import oxpy, sys; print('oxpy', oxpy.__file__, getattr(oxpy,'__version__',None))"
echo BUILD_CPU_OK
