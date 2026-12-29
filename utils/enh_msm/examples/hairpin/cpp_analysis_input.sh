#!/bin/bash
# usage: cpp_analysis_input.sh <analysis dir> <arm> <base> <native.conf> <binary> [threads]   (writes and runs the oxDNA_msm analysis of one arm)
D=$1; ARM=$2; BASE=$3; NATIVE=$4; BIN=$5; TH=${6:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
cat > $D/$ARM.in <<EOT
mode = analyse
run_list = $D/$ARM.runs
obs_columns = 1,2
obs_skip_rows = 1
trajectory_file = trajectory.dat
topology = $HERE/initial.top
rmsd_reference = $NATIVE
n_clusters = 100
lags = 2,4,8,16,32
frame_dt = 2500
set_feature = 0
set_a_min = 4.5
set_b_max = 1.5
n_bootstrap = 100
ck_bootstrap = 60
n_threads = $TH
seed = 1
direct_run_list = $D/direct.runs
direct_frame_dt = 10000
direct_a_min = 5
direct_b_max = 1
output = $D/$ARM
EOT
nice -n 19 $BIN $D/$ARM.in
