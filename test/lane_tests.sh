#!/bin/bash
# Lane hook for tools/enh_env/lane_build_test.sh (branch enh/msm-adaptive): oxDNA_msm on the compute node of a build.
# Environment: OXDNA_PREFIX (install prefix of this build), ENH_VARIANT (cpu|cuda|mpi), W (scratch directory).
#  1. oxDNA_msm --selftest (known-answer tests incl. the non-Markovian negative control)
#  2. adaptive smoke with the engine of this build: 3 seed runs + 2 rounds x 8 runs of the 8-bp DNA duplex (test/DNA/DSDNA8),
#     CPU backend; in the cuda variant the CUDA backend with 2 runs per GPU (GPU slot assignment)
#  3. Python cross-check (utils/enh_msm/tests) against the C++ tool when pytest is available (cpu variant)
set -u
SRC=$(cd "$(dirname "$0")/.." && pwd)
BIN=${OXDNA_PREFIX:?}/bin
W=${W:-$(mktemp -d)}
VAR=${ENH_VARIANT:-cpu}
[ -x "$BIN/oxDNA_msm" ] || { echo "CHECK oxDNA_msm built FAIL (no $BIN/oxDNA_msm)"; exit 1; }
"$BIN/oxDNA_msm" --selftest > "$W/selftest.txt" 2>&1 && echo "CHECK oxDNA_msm_selftest PASS" || { cat "$W/selftest.txt"; echo "CHECK oxDNA_msm_selftest FAIL"; exit 1; }

D=$SRC/test/DNA/DSDNA8
BACKEND=CPU; EXTRA=""; GPUS=""
if [ "$VAR" = cuda ]; then BACKEND=CUDA; EXTRA="CUDA_list = verlet"; GPUS="gpus = 0
runs_per_gpu = 2"; fi
mkdir -p "$W/msm_smoke" && cd "$W/msm_smoke"
cp "$D/dsdna8.top" "$D/init.dat" .
cat > template.in <<EOT
backend = $BACKEND
$EXTRA
sim_type = MD
interaction_type = DNA
thermostat = john
newtonian_steps = 103
diff_coeff = 2.5
T = 20C
dt = 0.005
verlet_skin = 0.05
seed = @SEED@
steps = @STEPS@
topology = dsdna8.top
conf_file = @CONF@
refresh_vel = 1
trajectory_file = trajectory.dat
print_conf_interval = 500
energy_file = energy.dat
print_energy_every = 500
no_stdout_energy = 1
restart_step_counter = 1
time_scale = linear
data_output_1 = {
	print_every = 500
	name = obs.dat
	col_1 = { type = step }
	col_2 = { type = distance
		particle_1 = 0
		particle_2 = 15
		PBC = false }
	col_3 = { type = potential_energy }
}
EOT
: > seeds.txt
for s in 1 2 3; do
  mkdir -p seed$s && cp dsdna8.top seed$s/ && sed "s/@SEED@/$s/;s/@STEPS@/5000/;s#@CONF@#../init.dat#" template.in > seed$s/input
  (cd seed$s && "$BIN/oxDNA" input > out.txt 2>&1) || { cat seed$s/out.txt | tail -5; echo "CHECK msm_seed_runs_$VAR FAIL"; exit 1; }
  echo "$PWD/seed$s" >> seeds.txt
done
cat > adaptive.in <<EOT
mode = adaptive
oxdna_binary = $BIN/oxDNA
template_input = $PWD/template.in
topology = $PWD/dsdna8.top
workdir = $PWD/campaign
seed_run_list = $PWD/seeds.txt
strategy = least_counts
rounds = 2
runs_per_round = 8
steps_per_run = 5000
obs_columns = 1,2
obs_skip_rows = 1
n_clusters = 6
n_workers = 4
n_threads = 2
$GPUS
EOT
"$BIN/oxDNA_msm" adaptive.in > adaptive.log 2>&1 && [ "$(wc -l < campaign/runs.list)" = 19 ] && echo "CHECK oxDNA_msm_adaptive_$VAR PASS" || { tail -5 adaptive.log; echo "CHECK oxDNA_msm_adaptive_$VAR FAIL"; exit 1; }
ls campaign/runs.list | sed 's#.*#&#' > /dev/null
awk '{print $1}' campaign/runs.list > all_runs.txt
cat > analyse.in <<EOT
mode = analyse
run_list = $PWD/all_runs.txt
obs_columns = 1,2
obs_skip_rows = 1
n_clusters = 6
lags = 1,2
n_bootstrap = 10
ck_bootstrap = 10
output = $PWD/analysis
EOT
"$BIN/oxDNA_msm" analyse.in > analyse.log 2>&1 && grep -q "^n_trajectories 19" analysis.txt && echo "CHECK oxDNA_msm_analyse_$VAR PASS" || { tail -5 analyse.log; echo "CHECK oxDNA_msm_analyse_$VAR FAIL"; exit 1; }

if [ "$VAR" = cpu ] && python3 -c "import pytest, numpy, scipy" 2>/dev/null; then
  (cd "$SRC/utils/enh_msm" && OXDNA_MSM="$BIN/oxDNA_msm" python3 -m pytest -q tests > "$W/pytest.txt" 2>&1) && echo "CHECK enh_msm_python_and_cpp_crosscheck PASS" || { tail -15 "$W/pytest.txt"; echo "CHECK enh_msm_python_and_cpp_crosscheck FAIL"; exit 1; }
fi
exit 0
