#!/bin/bash
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p general
#SBATCH -q private
#SBATCH -t 0-00:30
#SBATCH -c 4
#SBATCH --mem=16GB
#SBATCH -J enh_bench_sens
#SBATCH -o /scratch/%u/oxdna_enh/logs/bench_%x_%j.out
# Which input setting makes a small CUDA MD run 10x slower? One process, DSDNA8 (16 nt), 20000 steps, one setting changed at a time
# (baseline = bench_mps_phx.sh input). Submit: sbatch --gres=gpu:a6000:1 bench_sensitivity_phx.sh   (any GPU type)
set -uo pipefail
export ENH_ROOT=/scratch/$USER/oxdna_enh
. "$ENH_ROOT/tools/env.sh" cuda
SRC="$ENH_ROOT/src/oxDNA"; W="$ENH_ROOT/bench/sens_${SLURM_JOB_ID:-0}"; rm -rf "$W"; mkdir -p "$W"
echo "=== $(date) $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
base() { cat <<EOT
interaction_type = ${IT:-DNA2}
salt_concentration = 0.5
T = 20C
dt = 0.005
topology = dsdna8.top
conf_file = init.dat
backend = CUDA
backend_precision = mixed
CUDA_list = verlet
CUDA_sort_every = ${SORT:-0}
sim_type = MD
steps = 20000
thermostat = john
newtonian_steps = 103
diff_coeff = 2.5
verlet_skin = ${SKIN:-0.5}
refresh_vel = 1
trajectory_file = ${TRAJ:-/dev/null}
energy_file = energy.dat
print_energy_every = ${PE:-20000}
print_conf_interval = ${PC:-20000}
log_file = log.dat
no_stdout_energy = 1
restart_step_counter = 1
time_scale = linear
seed = 11
EOT
}
run() { # label, then VAR=value settings
  local lab=$1; shift; local d="$W/$lab"; mkdir -p "$d"; cp "$SRC/test/DNA/DSDNA8/dsdna8.top" "$SRC/test/DNA/DSDNA8/init.dat" "$d/"
  (cd "$d" && env "$@" bash -c "$(declare -f base); base" > input && "$OXDNA_BIN" input > out.txt 2>&1)
  local t=$(grep -o "Total Running Time: [0-9.]* s" "$d/log.dat" | grep -o "[0-9.]* s" | tr -d ' s')
  local u=$(grep -o "updated [0-9]* times" "$d/log.dat" | grep -o "[0-9]*")
  echo "$lab: $(python -c "print('%.0f steps/s'%(20000/$t))") (run time $t s, list updates $u)"
}
run baseline X=1
run skin0.05 SKIN=0.05
run skin0.2 SKIN=0.2
run interaction_DNA IT=DNA
run print_every_500 PE=500 PC=500 TRAJ=traj.dat
run sort_every_500 SORT=500
run skin0.05_DNA_print500 SKIN=0.05 IT=DNA PE=500 TRAJ=traj.dat
