#!/bin/bash
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p general
#SBATCH -q private
#SBATCH -t 0-01:30
#SBATCH -c 16
#SBATCH --mem=32GB
#SBATCH -J enh_build_mpi
#SBATCH -o /scratch/%u/oxdna_enh/logs/build_mpi_%j.out
# CPU + MPI build (PT_VMMC, oxpy for the mpi4py REMD example) with openmpi/4.1.7 (HPC-X) + gcc 12.3.0 on a phx compute node.
# The executable is named oxDNA_mpi (src/CMakeLists.txt: exe_name). Submit: sbatch build_phx_mpi.sh. REBUILD=1 wipes the build dir.
set -euo pipefail
export ENH_ROOT=/scratch/$USER/oxdna_enh
. "$ENH_ROOT/tools/env.sh" mpi
SRC0="$ENH_ROOT/src/oxDNA"; SRC="$ENH_ROOT/src/oxDNA_mpi"; B="$ENH_ROOT/build/mpi"; J="${SLURM_CPUS_PER_TASK:-8}"
if [ -n "${ENH_LANE:-}" ]; then SRC0="$ENH_ROOT/src_lanes/$ENH_LANE"; SRC="$ENH_ROOT/src_lanes/${ENH_LANE}_mpi"; B="$ENH_ROOT/build/lanes/$ENH_LANE/mpi"; fi
# master f36f1f3a does not compile with -DMPI=ON (PT_VMMC_CPUBackend.cpp calls strcat() on std::string members of VMMC_CPUBackend).
# The pristine source stays in $SRC0; the MPI build uses a copy with tools/enh_env/patches/*.patch applied.
rm -rf "$SRC"; mkdir -p "$SRC"; cp -a "$SRC0"/. "$SRC"/
# only patches that still apply (a lane branch may already contain the fix)
for p in "$ENH_ROOT"/tools/patches/0001*.patch; do if (cd "$SRC" && patch -p1 -N --dry-run -s < "$p" >/dev/null 2>&1); then (cd "$SRC" && patch -p1 -N < "$p"); else echo "patch $(basename $p) not applicable (already fixed?)"; fi; done
echo "$(cat $SRC0/COMMIT)+patch0001-if-applicable" > "$SRC/COMMIT"
rm -rf "$B"   # the source copy is fresh at every run
mkdir -p "$B" "$OXDNA_PREFIX/bin" "$OXDNA_PREFIX/python"
echo "host $(hostname) commit $(cat $SRC/COMMIT) python $(which python) $(python --version) gcc $(gcc -dumpfullversion) mpicxx $(mpicxx --showme:version 2>&1|head -1) cmake $(cmake --version | head -1)"
cmake -S "$SRC" -B "$B" -DPython=ON -DNATIVE_COMPILATION=OFF -DCMAKE_BUILD_TYPE=Release -DCUDA=OFF -DMPI=ON -DZSTD_ENABLED=OFF 2>&1 | tail -25
nice -n 10 cmake --build "$B" -j "$J" 2>&1 | tail -15
find "$B/bin" -maxdepth 1 -type f -perm -u+x -exec cp -f {} "$OXDNA_PREFIX/bin/" \;   # every executable, incl. new lane targets
rm -rf "$OXDNA_PREFIX/python/oxpy"; cp -r "$B/python/oxpy" "$OXDNA_PREFIX/python/oxpy"
cp -f "$SRC/COMMIT" "$OXDNA_PREFIX/COMMIT"
python -c "import oxpy; print('oxpy', oxpy.__file__)"
echo BUILD_MPI_OK
