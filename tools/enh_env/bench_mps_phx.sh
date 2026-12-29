#!/bin/bash
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p general
#SBATCH -q private
#SBATCH -t 0-01:00
#SBATCH -c 8
#SBATCH --mem=24GB
#SBATCH -J enh_bench
#SBATCH -o /scratch/%u/oxdna_enh/logs/bench_%x_%j.out
# Short throughput benchmark of the CUDA build: steps/s of one oxDNA MD process, with 1, 2, 4 (8) processes sharing ONE GPU,
# without and with NVIDIA MPS, for two small systems (DSDNA8 = 16 nt DNA2, 1KIS = 32 nt RNA2 kissing complex), plus a one-core CPU
# baseline. Submit once per GPU type:  sbatch -J enh_bench_a100 --gres=gpu:a100:1 bench_mps_phx.sh   (also v100, a6000)
# Result: $ENH_ROOT/bench/<job name>_<jobid>.csv (columns: gpu,system,mps,nproc,steps,per_proc_steps_per_s_mean,min,max,aggregate_steps_per_s).
# Rate = steps / "Total Running Time" of log.dat of each process (excludes start-up); processes start together.
# MPS: a private daemon (pipe/log dir under $TMPDIR) is started only when none of OUR OWN control daemons is alive on the node, and
# is shut down at the end (never a daemon with clients). Another user's daemon cannot be shared and is ignored.
set -uo pipefail
export ENH_ROOT=/scratch/$USER/oxdna_enh
. "$ENH_ROOT/tools/env.sh" cuda
SRC="$ENH_ROOT/src/oxDNA"; NAME="${SLURM_JOB_NAME:-enh_bench}"; W="$ENH_ROOT/bench/work_${NAME}_${SLURM_JOB_ID:-0}"
OUT="$ENH_ROOT/bench/${NAME}_${SLURM_JOB_ID:-0}.csv"
STEPS="${STEPS:-20000}"; CPU_STEPS="${CPU_STEPS:-200000}"; NPROCS="${NPROCS:-1 2 4 8}"
rm -rf "$W"; mkdir -p "$W" "$ENH_ROOT/bench"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
echo "=== $(date) host $(hostname) gpu $GPU steps $STEPS visible=$CUDA_VISIBLE_DEVICES"; nvidia-smi --query-gpu=name,compute_cap,clocks.sm,clocks.max.sm,power.limit,persistence_mode --format=csv
echo "gpu,system,mps,nproc,steps,per_proc_steps_per_s_mean,min,max,aggregate_steps_per_s" > "$OUT"

mkinput() { # system backend dir seed steps
  local sys=$1 be=$2 d=$3 seed=$4 st=$5; mkdir -p "$d"
  if [ "$sys" = dsdna8 ]; then
    cp "$SRC/test/DNA/DSDNA8/dsdna8.top" "$SRC/test/DNA/DSDNA8/init.dat" "$d/"
    cat > "$d/input" <<EOT
interaction_type = DNA2
salt_concentration = 0.5
T = 20C
dt = 0.005
topology = dsdna8.top
conf_file = init.dat
EOT
  else
    cp /scratch/$USER/oxdna_enh/bench/1KIS/{1kis.top,1kis.dat,rna_sequence_dependent_parameters.txt} "$d/"
    cat > "$d/input" <<EOT
interaction_type = RNA2
salt_concentration = 0.125
use_average_seq = false
seq_dep_file = rna_sequence_dependent_parameters.txt
mismatch_repulsion = false
T = 310.15K
dt = 0.003
topology = 1kis.top
conf_file = 1kis.dat
EOT
  fi
  cat >> "$d/input" <<EOT
backend = $be
backend_precision = mixed
CUDA_list = verlet
CUDA_sort_every = 0
sim_type = MD
steps = $st
thermostat = john
newtonian_steps = 103
diff_coeff = 2.5
verlet_skin = 0.5
refresh_vel = 1
trajectory_file = /dev/null
energy_file = energy.dat
print_energy_every = $st
print_conf_interval = $st
log_file = log.dat
no_stdout_energy = 1
restart_step_counter = 1
time_scale = linear
seed = $seed
EOT
}

run_group() { # system mps nproc steps backend label
  local sys=$1 mps=$2 np=$3 st=$4 be=$5 lab=$6; local dir="$W/${sys}_${lab}_${mps}_${np}"
  for i in $(seq 1 "$np"); do mkdir -p "$dir/p$i"; mkinput "$sys" "$be" "$dir/p$i" "$((1000+i))" "$st"; done
  for i in $(seq 1 "$np"); do (cd "$dir/p$i" && if [ "$be" = CPU ]; then nice -n 5 "$OXDNA_BIN" input > out.txt 2>&1; else "$OXDNA_BIN" input > out.txt 2>&1; fi) & done
  wait
  python - "$dir" "$np" "$st" "$GPU" "$sys" "$mps" "$lab" >> "$OUT" <<'PY'
import re, sys
d, np_, st, gpu, sysn, mps, lab = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7]
r = []
for i in range(1, np_ + 1):
    try: t = float(re.search(r"Total Running Time: ([0-9.eE+-]+) s", open(f"{d}/p{i}/log.dat").read()).group(1)); r.append(st / t)
    except Exception: r.append(float("nan"))
ok = [x for x in r if x == x]
if len(ok) != np_: print(f"WARNING failed processes in {d}: {np_-len(ok)} of {np_}", file=sys.stderr)
if ok: print(f"{gpu if lab=='gpu' else 'cpu1core'},{sysn},{mps},{np_},{st},{sum(ok)/len(ok):.1f},{min(ok):.1f},{max(ok):.1f},{sum(ok):.1f}")
PY
}

# ---- CPU baseline: one core, same MD input -------------------------------------------------------------------
for s in dsdna8 1kis; do run_group $s cpu 1 "$CPU_STEPS" CPU cpu; done

# ---- GPU without MPS --------------------------------------------------------------------------------------------
for s in dsdna8 1kis; do for n in $NPROCS; do run_group $s off $n "$STEPS" CUDA gpu; done; done

# ---- GPU with MPS ----------------------------------------------------------------------------------------------------
MPSDIR="${TMPDIR:-/tmp}/mps_enh_${SLURM_JOB_ID:-0}"; mkdir -p "$MPSDIR/pipe" "$MPSDIR/log"
if pgrep -u "$USER" -f "nvidia-cuda-mps-control -d" >/dev/null; then
  echo "an MPS control daemon of ours is already running on this node: not starting another one (skipping MPS runs)"; MPS_OK=0
elif ! command -v nvidia-cuda-mps-control >/dev/null; then echo "nvidia-cuda-mps-control not found: no MPS runs"; MPS_OK=0
else
  export CUDA_MPS_PIPE_DIRECTORY="$MPSDIR/pipe" CUDA_MPS_LOG_DIRECTORY="$MPSDIR/log"
  nvidia-cuda-mps-control -d && sleep 2 && MPS_OK=1 || MPS_OK=0
  echo "MPS daemon started: ok=$MPS_OK dir=$MPSDIR"
fi
if [ "$MPS_OK" = 1 ]; then
  for s in dsdna8 1kis; do for n in $NPROCS; do run_group $s on $n "$STEPS" CUDA gpu; done; done
  echo "--- MPS control.log (client lines):"; grep -c "NEW CLIENT" "$MPSDIR/log/control.log"; tail -4 "$MPSDIR/log/control.log"
  echo "--- server log tail:"; tail -3 "$MPSDIR/log/server.log" 2>/dev/null
  # verification that the processes really went through the MPS server: run a 4-process group and list GPU compute apps meanwhile
  d="$W/verify"; for i in 1 2 3 4; do mkdir -p "$d/p$i"; mkinput dsdna8 CUDA "$d/p$i" "$((2000+i))" 60000; (cd "$d/p$i" && "$OXDNA_BIN" input > out.txt 2>&1) & done
  sleep 8; echo "--- nvidia-smi compute apps during 4 MPS clients:"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv; wait
  echo quit | nvidia-cuda-mps-control; sleep 1
  unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
  pgrep -u "$USER" -f "nvidia-cuda-mps" >/dev/null && echo "WARNING: MPS processes still alive" || echo "MPS daemon shut down"
fi
echo "=== results $OUT"; cat "$OUT"
mkdir -p "$ENH_ROOT/bench/keep"; rm -rf "$W"
