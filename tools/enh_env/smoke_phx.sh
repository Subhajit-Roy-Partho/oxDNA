#!/bin/bash
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p general
#SBATCH -q private
#SBATCH -t 0-01:30
#SBATCH -c 8
#SBATCH --mem=24GB
#SBATCH -J enh_smoke
#SBATCH -o /scratch/%u/oxdna_enh/logs/smoke_%x_%j.out
# Verification of one build variant on a compute node. Variant from $VARIANT (cpu|cuda|mpi), default cpu.
#   cpu : sbatch --export=ALL,VARIANT=cpu  -J enh_smoke_cpu  smoke_phx.sh
#   cuda: sbatch --export=ALL,VARIANT=cuda -J enh_smoke_cuda -G 1 [-C <feature>|-w <node>] smoke_phx.sh
#   mpi : sbatch --export=ALL,VARIANT=mpi  -J enh_smoke_mpi  -c 8 smoke_phx.sh
# Lane branches: export ENH_LANE=<lane> (done by lane_build_test.sh); then the source tree is $ENH_ROOT/src_lanes/<lane>, the prefix install/lanes/<lane>/<variant>.
# Work dir: $ENH_ROOT/smoke/<job name> (wiped at the start, a COPY of test/ and examples/, the source tree is never written; use distinct -J names for concurrent runs).
# Every check prints "CHECK <name> PASS|FAIL"; the script exits 0 only if no check failed.
set -uo pipefail
VARIANT="${VARIANT:-cpu}"
export ENH_ROOT=/scratch/$USER/oxdna_enh
. "$ENH_ROOT/tools/env.sh" "$VARIANT"
SRC="$ENH_ROOT/src/oxDNA"; [ -n "${ENH_LANE:-}" ] && SRC="$ENH_ROOT/src_lanes/$ENH_LANE"; W="$ENH_ROOT/smoke/${SLURM_JOB_NAME:-enh_smoke_$VARIANT}"; NC="${SLURM_CPUS_PER_TASK:-4}"
rm -rf "$W"; mkdir -p "$W"; cp -r "$SRC/test" "$SRC/examples" "$SRC/analysis" "$W/"
FAILS=0
check() { # name, command...
  local n="$1"; shift
  if "$@" > "$W/chk_$n.log" 2>&1; then echo "CHECK $n PASS"; else echo "CHECK $n FAIL (see $W/chk_$n.log)"; tail -5 "$W/chk_$n.log"; FAILS=$((FAILS+1)); fi
}
export OMPI_MCA_rmaps_base_oversubscribe=1   # mpirun inside a 1-task allocation: allow more ranks than Slurm slots
echo "=== $(date) host $(hostname) variant $VARIANT cores $NC commit $(cat $SRC/COMMIT)"
echo "gcc $(gcc -dumpfullversion)  python $(python --version 2>&1) at $(which python)"
md5sum "$OXDNA_BIN"; ls -la "$OXDNA_PREFIX/bin"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv

# ---- 1. oxpy import ------------------------------------------------------------------------------------------
python - <<'PY' || { echo "CHECK oxpy_import FAIL"; FAILS=$((FAILS+1)); }
import oxpy, sys, importlib.metadata as m
print("python", sys.version.split()[0], "oxpy", oxpy.__file__)
try: print("oxpy version attr:", oxpy.__version__)
except Exception as e: print("no __version__:", e)
import oxpy.core; print("core:", oxpy.core.__file__)
print("CHECK oxpy_import PASS")
PY

# ---- 2. executable smoke (DSDNA8: all backends in the suite) -------------------------------------------------
if [ "$VARIANT" != mpi ]; then
  for t in MD MC VMMC VMMC_DNA2 FFS_MD; do
    d="$W/test/DNA/DSDNA8/$t"
    check "exe_$t" bash -c "cd $d && $OXDNA_BIN quick_input steps=3000 log_file=smoke_log.dat no_stdout_energy=0 | tail -3 && ! grep -q ERROR smoke_log.dat && test -s last_conf.dat"
  done
fi

# ---- 3. repository test suite at 'quick' level (one folder per process, parallel); needs the exe -------------
if [ "$VARIANT" = cpu ]; then
  grep -v -e '^#' -e '^$' "$W/test/test_folder_list.txt" | grep -v '^OXPY$' > "$W/folders.txt"
  runone() { local f="$1"; local tag=$(echo "$f" | tr / _); echo "$f" > "$W/list_$tag.txt"
             (cd "$W/test" && python TestSuite.py "$W/list_$tag.txt" "$OXDNA_BIN" quick > "$W/suite_$tag.log" 2>&1; echo "$f rc=$?" >> "$W/suite_summary.txt"); }
  export -f runone; export W OXDNA_BIN
  nice -n 5 xargs -P "$NC" -I{} bash -c 'runone {}' < "$W/folders.txt"
  echo "--- repository suite (quick level) per-folder summary:"; sort "$W/suite_summary.txt"
  grep -h "Summary for level" -A1 "$W"/suite_*.log | grep "Passed/Total" | awk -F'[ /]' '{p+=$(NF-1); t+=$NF} END {print "TOTAL passed/total =", p"/"t}'
  # FAIL if any folder's log has a CRITICAL/WARNING failure
  check suite_quick bash -c "! grep -l -E 'CRITICAL|WARNING' $W/suite_*.log"
  # oxpy-level test (python is the 'executable')
  # test/OXPY: the suite compares text files exactly; the reference was produced on another machine and a 1000-step MD run
  # amplifies round-off, so the text diff may fail in the last digit (seen: 3.6e-5). Run it, then compare numerically (tol 1e-3).
  (cd "$W/test" && printf 'OXPY\n' > "$W/list_oxpy.txt" && python TestSuite.py "$W/list_oxpy.txt" python oxpy > "$W/suite_oxpy.log" 2>&1)
  check suite_oxpy_numeric python - "$W/test/OXPY" <<'PY'
import re, sys, numpy as np
d = sys.argv[1]
def rd(f): return np.array([[float(x) for x in re.findall(r"-?\d+\.\d+(?:e[-+]?\d+)?", l)] for l in open(f)])
m = 0.
for a in ("first", "last"):
    x = rd(f"{d}/{a}_nucleotide.dat"); y = rd(f"{d}/{a}_nucleotide_correct.dat"); assert x.shape == y.shape; m = max(m, abs(x - y).max())
print("max |diff| vs reference:", m); sys.exit(0 if m < 1e-3 else 1)
PY
fi

# ---- 3b. oat unit tests (they drive oxpy and the trajectory readers) ------------------------------------------------
if [ "$VARIANT" = cpu ] && { [ -z "${ENH_LANE:-}" ] || [ "${RUN_OAT:-0}" = 1 ]; }; then   # 18 min: master by default, lane builds only with RUN_OAT=1
  check oat_pytest bash -c "cd $W/analysis && timeout 1500 python -m pytest tests/test_cli -q -x -p no:cacheprovider 2>&1 | tail -15; exit \${PIPESTATUS[0]}"
fi

# ---- 4. oxpy examples ----------------------------------------------------------------------------------------
BK=CPU; [ "$VARIANT" = cuda ] && BK=CUDA
check oxpy_example_run bash -c "cd $W/examples/OXPY && python run.py"
if [ "$VARIANT" != mpi ]; then
  # OXPY_FFS: copy of the example, small budgets (flux: 1 success; SHOOT_01: 48 attempts from the shipped success_0.dat)
  # master f36f1f3a: the shipped OXPY_FFS scripts set print_*_every = 1e20, which the input parser (#260) now rejects as out of
  # range (max 9.22e18) -> every worker dies. patches/0002 changes 1e20 to 1e18; applied to the COPY in $W only.
  (cd "$W" && patch -p1 -N -s < "$ENH_ROOT/tools/patches/0002-oxpy_ffs-example-print-interval-1e18.patch" || echo "patch 0002 not applicable (already fixed in this tree?)")
  F="$W/examples/OXPY_FFS/example"
  sed -i "s/^ncpus = .*/ncpus = $NC/; s/^desired_success_count = .*/desired_success_count = 1/" "$F/FLUX/ffs.toml"
  sed -i "s/^backend = CPU/backend = $BK/" "$F/input"
  [ "$BK" = CUDA ] && sed -i "s#^backend = CUDA#backend = CUDA\nCUDA_list = verlet\nCUDA_sort_every = 0#" "$F/input"
  sed -i "s#^seq_dep_file = .*#seq_dep_file = $SRC/oxDNA2_sequence_dependent_parameters.txt#" "$F/input"
  rm -f "$F"/FLUX/success_*.dat.bak
  for s in "$F"/SHOOT_01_dist_m3_m2; do
    sed -i "s/^ncpus = .*/ncpus = $NC/; s/^total_simulations = .*/total_simulations = 48/" "$s/ffs.toml"
  done
  check ffs_shoot01 bash -c "cd $F/SHOOT_01_dist_m3_m2 && timeout 1500 python $W/examples/OXPY_FFS/scripts/ffs_shoot.py ffs.toml"
  mkdir -p "$W/ffs_flux" && cp -r "$F/FLUX" "$W/ffs_flux/FLUX" && cp "$F/input" "$F/init_conf.dat" "$F/topology.top" "$W/ffs_flux/" && rm -f "$W/ffs_flux/FLUX/success_0.dat"
  if [ "$BK" = CUDA ]; then
    # oxpy FLUX stage = python loop with manager.run(1) per step + host copy of the configuration every step: ~10x+ slower on a GPU
    # than on one CPU core (SHOOT 48 attempts: 5 s CPU, 60 s V100). One success needs ~5.6e5 steps, so cap the check and report a timeout as SKIP.
    # the workers are child processes: run in a own session and kill the whole process group on the cap (a plain `timeout` leaves
    # orphaned GPU workers that slow every later GPU check by 10x or more)
    setsid bash -c "cd $W/ffs_flux/FLUX && exec python $W/examples/OXPY_FFS/scripts/ffs_flux.py ffs.toml" > "$W/chk_ffs_flux.log" 2>&1 &
    fpid=$!; ( sleep 300; kill -TERM -- -$fpid 2>/dev/null; sleep 5; kill -KILL -- -$fpid 2>/dev/null ) & ftimer=$!
    wait $fpid; rc=$?; kill $ftimer 2>/dev/null; kill -KILL -- -$fpid 2>/dev/null; [ $rc = 143 ] || [ $rc = 137 ] && rc=124
    if [ $rc = 0 ]; then echo "CHECK ffs_flux PASS"; elif [ $rc = 124 ]; then echo "CHECK ffs_flux SKIP (300 s cap reached on GPU; use the CPU build for OXPY_FFS)"; else echo "CHECK ffs_flux FAIL rc=$rc"; FAILS=$((FAILS+1)); fi
  else
    check ffs_flux bash -c "cd $W/ffs_flux/FLUX && timeout 1500 python $W/examples/OXPY_FFS/scripts/ffs_flux.py ffs.toml"
  fi
fi

# ---- 5. variant-specific -------------------------------------------------------------------------------------
if [ "$VARIANT" = cuda ]; then
  nvidia-smi -L || { echo "no GPU on this node"; FAILS=$((FAILS+1)); }
  echo "--- embedded GPU code (SASS per arch) in liboxdna_common.so:"; cuobjdump --list-elf "$OXDNA_PREFIX/lib/liboxdna_common.so" | grep -o 'sm_[0-9]*' | sort | uniq -c
  echo "--- embedded PTX:"; cuobjdump --list-ptx "$OXDNA_PREFIX/lib/liboxdna_common.so" | grep -o 'sm_[0-9]*' | sort | uniq -c
  ldd "$OXDNA_BIN" | grep -E "oxdna_common|cuda|libstdc" 
  # 5a CPU-vs-CUDA MD on DSDNA8 (same binary): 4 independent seeds each (the RNG streams differ, so runs are not identical),
  # 2e5 steps, mean U/N after 20 % burn-in; difference of the means must be < 4 SEM (SEM from the 4 run means).
  D="$W/cuda_md"; mkdir -p "$D"
  for b in cpu gpu; do for sd in 1 2 3 4; do
    mkdir -p "$D/$b$sd"; cp "$W/test/DNA/DSDNA8/dsdna8.top" "$W/test/DNA/DSDNA8/init.dat" "$D/$b$sd/"
    cat > "$D/$b$sd/input" <<EOT
backend = $( [ $b = gpu ] && echo CUDA || echo CPU )
backend_precision = mixed
CUDA_list = verlet
CUDA_sort_every = 0
sim_type = MD
steps = 200000
newtonian_steps = 103
diff_coeff = 2.50
thermostat = john
T = 20C
dt = 0.005
verlet_skin = 0.05
topology = dsdna8.top
conf_file = init.dat
trajectory_file = traj.dat
refresh_vel = 1
log_file = log.dat
no_stdout_energy = 1
restart_step_counter = 1
energy_file = energy.dat
print_conf_interval = 1e6
print_energy_every = 500
time_scale = linear
seed = 4242$sd
EOT
  done; done
  check cuda_md_cpu bash -c "for sd in 1 2 3 4; do (cd $D/cpu\$sd && $OXDNA_BIN input) & done; wait; for sd in 1 2 3 4; do test -s $D/cpu\$sd/energy.dat || exit 1; done"
  # sequential: several processes on one GPU WITHOUT MPS are time-sliced (aggregate throughput falls below one process, see bench_mps_phx.sh)
  check cuda_md_gpu bash -c "for sd in 1 2 3 4; do (cd $D/gpu\$sd && $OXDNA_BIN input) || exit 1; test -s $D/gpu\$sd/energy.dat && grep -qi cuda $D/gpu\$sd/log.dat || exit 1; done"
  python - "$D" <<'PY' && echo "CHECK cuda_vs_cpu_energy PASS" || { echo "CHECK cuda_vs_cpu_energy FAIL"; FAILS=$((FAILS+1)); }
import sys, numpy as np
D=sys.argv[1]; r={}
for b in ("cpu","gpu"):
    m=[]
    for sd in (1,2,3,4):
        a=np.loadtxt(f"{D}/{b}{sd}/energy.dat"); e=a[len(a)//5:,1]; m.append(e.mean())   # col 2 = potential energy per particle
    m=np.array(m); r[b]=(m.mean(), m.std(ddof=1)/2.); print(b, "run means", np.round(m,4), "mean U/N %.4f +- %.4f (SEM, 4 runs)"%r[b])
d=abs(r["cpu"][0]-r["gpu"][0]); s=np.hypot(r["cpu"][1],r["gpu"][1]); print("difference %.4f = %.2f SEM"%(d,d/s))
sys.exit(0 if np.isfinite(d) and d < 4*s else 1)
PY
  # 5b repository CUDA unit test (NA interaction, CPU vs GPU forces/energies)
  check cuda_unit_NA bash -c "cd $W/test/CUDA/NA && OXDNA_BIN=$OXDNA_BIN python test_cuda_na.py $OXDNA_BIN"
  # 5c oxpy with the CUDA backend
  mkdir -p "$W/oxpy_cuda" && cp "$W/test/OXPY"/{dsdna8.top,init.dat,input} "$W/oxpy_cuda/"
  cat > "$W/oxpy_cuda/run.py" <<'EOT'
import oxpy
with oxpy.Context():
    inp = oxpy.InputFile(); inp.init_from_filename("input")
    inp["conf_file"]="init.dat"; inp["backend"]="CUDA"; inp["CUDA_list"]="verlet"; inp["CUDA_sort_every"]="0"
    m = oxpy.OxpyManager(inp); m.run(2000); e = m.system_energy()
    print("CUDA oxpy energy after 2000 steps:", e); assert e == e and abs(e) < 1e6
    del m
print("CUDA_OXPY_DONE")
EOT
  check oxpy_cuda bash -c "cd $W/oxpy_cuda && python run.py | tail -2 | grep -q CUDA_OXPY_DONE"
  # 5d FFS_MD on CUDA (DNA kernels): the repository input with backend = CUDA
  D2="$W/cuda_ffs"; cp -r "$W/test/DNA/DSDNA8" "$D2"
  check cuda_ffs_md bash -c "cd $D2/FFS_MD && sed -i 's/^backend = CPU/backend = CUDA\nbackend_precision = mixed\nCUDA_list = verlet\nCUDA_sort_every = 0/; s/^steps = .*/steps = 20000/' quick_input && $OXDNA_BIN quick_input log_file=l.dat"
fi

if [ "$VARIANT" = mpi ]; then
  M="$W/pt_vmmc"; cp -r "$W/examples/PARALLEL_TEMPERING" "$M"
  check mpi_ptvmmc bash -c "cd $M && sed -i 's/^steps = .*/steps = 20000/; s/^print_conf_interval.*/print_conf_interval = 5000/' inputPT && mpirun -n 4 $OXDNA_BIN inputPT > pt.out 2>&1; rc=\$?; tail -8 pt.out; ls; test \$rc = 0 && test \$(ls mpi_*_energy.dat | wc -l) -ge 4 && test -s mpi_0_energy.dat"
  check mpi4py_hello bash -c "mpirun -n 4 python -c 'from mpi4py import MPI; c=MPI.COMM_WORLD; print(c.Get_rank(), c.Get_size(), MPI.Get_library_version().splitlines()[0])'"
  R="$W/examples/OXPY_REMD"
  sed -i 's/^steps = .*/steps = 20000/' "$R/input_md"
  check oxpy_remd bash -c "cd $R && bash clean.sh >/dev/null 2>&1; mpirun -n 4 python remd.py input_md && test -s history.json && python reshuffle.py input_md history.json reshuffled && test -s reshuffled_290K.dat && test -s reshuffled_345K.dat"
fi

# ---- 6. lane hook: test/lane_tests.sh of the lane tree (new tools and their tests); gets OXDNA_BIN, OXDNA_PREFIX, ENH_VARIANT, W ----
if [ -n "${ENH_LANE:-}" ] && [ -f "$SRC/test/lane_tests.sh" ]; then
  check lane_tests bash -c "cd $W/test && W=$W bash $SRC/test/lane_tests.sh"
fi
echo "=== done $(date): FAILS=$FAILS"
[ "$FAILS" = 0 ] && echo SMOKE_${VARIANT}_ALL_PASS || echo SMOKE_${VARIANT}_HAS_FAILURES
exit $((FAILS>0))
