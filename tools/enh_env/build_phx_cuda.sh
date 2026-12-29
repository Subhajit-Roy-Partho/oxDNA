#!/bin/bash
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p general
#SBATCH -q private
#SBATCH -t 0-04:00
#SBATCH -c 16
#SBATCH --mem=48GB
#SBATCH -J enh_build_cuda
#SBATCH -o /scratch/%u/oxdna_enh/logs/build_cuda_%j.out
# CUDA (mixed precision) + oxpy build of oxDNA (master f36f1f3a) with CUDA 12.6.1 + gcc 12.3.0 on a phx compute node.
# nvcc does not need a GPU, so this runs on a CPU node. Submit: sbatch build_phx_cuda.sh. REBUILD=1 wipes the build dir.
# Architectures (phx GPU nodes): 61 gtx1080, 70 V100, 75 rtx2080/rtx6000, 80 A100/A30, 86 A40/A6000, 89 rtx4500 (Ada), 90 H100 (sol).
# CUDA 12.6 is used because CUDA >= 13 dropped sm_61/sm_70 (GTX1080, V100 = most phx GPUs). SASS for each arch, PTX for 90.
# Override with ARCHS="70;80" for a quick build.
set -euo pipefail
export ENH_ROOT=/scratch/$USER/oxdna_enh
. "$ENH_ROOT/tools/env.sh" cuda
SRC="$ENH_ROOT/src/oxDNA"; B="$ENH_ROOT/build/cuda"; J="${SLURM_CPUS_PER_TASK:-8}"
if [ -n "${ENH_LANE:-}" ]; then SRC="$ENH_ROOT/src_lanes/$ENH_LANE"; B="$ENH_ROOT/build/lanes/$ENH_LANE/cuda"; fi
ARCHS="${ARCHS:-61-real;70-real;75-real;80-real;86-real;89-real;90}"
[ "${REBUILD:-0}" = 1 ] && rm -rf "$B"
mkdir -p "$B" "$OXDNA_PREFIX/bin" "$OXDNA_PREFIX/lib" "$OXDNA_PREFIX/python"
echo "host $(hostname) commit $(cat $SRC/COMMIT) python $(which python) $(python --version) gcc $(gcc -dumpfullversion) nvcc $(nvcc --version | tail -1) cmake $(cmake --version | head -1)"
cmake -S "$SRC" -B "$B" -DPython=ON -DNATIVE_COMPILATION=OFF -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DCUDA_DOUBLE=OFF \
      -DMPI=OFF -DZSTD_ENABLED=OFF -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" \
      -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$(which g++)" 2>&1 | tail -25
nice -n 10 cmake --build "$B" -j "$J" 2>&1 | tail -20
find "$B/bin" -maxdepth 1 -type f -perm -u+x -exec cp -f {} "$OXDNA_PREFIX/bin/" \;   # every executable, incl. new lane targets
# the CUDA build links a shared liboxdna_common (needed by oxpy); keep it next to the install (env.sh adds lib/ to LD_LIBRARY_PATH)
find "$B" -name '*.so' -not -path '*/python/*' -not -path '*/CMakeFiles/*' -exec cp -f {} "$OXDNA_PREFIX/lib/" \;
rm -rf "$OXDNA_PREFIX/python/oxpy"; cp -r "$B/python/oxpy" "$OXDNA_PREFIX/python/oxpy"
cp -f "$SRC/COMMIT" "$OXDNA_PREFIX/COMMIT"
echo "archs: $ARCHS" > "$OXDNA_PREFIX/ARCHS"
ls -la "$OXDNA_PREFIX/lib" "$OXDNA_PREFIX/bin"
cuobjdump --list-elf "$OXDNA_PREFIX/bin/oxDNA" 2>/dev/null | sed 's/.*\.\(sm_[0-9]*\).*/\1/' | sort | uniq -c || true
echo BUILD_CUDA_OK
