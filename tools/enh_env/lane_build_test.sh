#!/bin/bash
# Run LOCALLY from anywhere. Builds a LANE BRANCH (any worktree of the oxDNA clone, including new C++ targets such as
# oxDNA_umbrex / oxDNA_diag / oxDNA_msm) in the CPU, CUDA and MPI variants on phx compute nodes and tests every variant.
#
#   tools/enh_env/lane_build_test.sh <lane> <worktree> [cpu] [cuda] [mpi]        (default: cpu cuda mpi)
#   e.g. tools/enh_env/lane_build_test.sh umbrex <WORKTREES>/umbrex cpu cuda
#
# What it does: (1) copies the tracked + untracked-not-ignored files of the worktree to phx:/scratch/$USER/oxdna_enh/src_lanes/<lane>
# (COMMIT file = HEAD hash, '-dirty' if there are uncommitted changes), (2) deploys tools/enh_env, (3) submits one build job per variant
# (build_phx_<variant>.sh with ENH_LANE=<lane>; ALL executables of build/bin are installed, new CMake targets need nothing else) and one
# test job per variant that starts when its build succeeded (smoke_phx.sh: engine smoke, repository suite at 'quick' level for every folder
# of test/test_folder_list.txt (CPU variant), oxpy tests, then your own hook test/lane_tests.sh if it exists in the tree).
# Results: install/lanes/<lane>/<variant>/{bin,lib,python}; logs in /scratch/$USER/oxdna_enh/logs/ (build_<variant>_<id>.out,
# smoke_enh_<lane>_<variant>_<id>.out: look for 'CHECK ... PASS|FAIL' and SMOKE_<variant>_ALL_PASS). Use in your own jobs:
#   export ENH_LANE=<lane>; source /scratch/$USER/oxdna_enh/tools/env.sh cuda     # -> $OXDNA_BIN, python with oxpy of YOUR build
# Hook contract (optional): test/lane_tests.sh in your tree is run on the compute node with OXDNA_BIN, OXDNA_PREFIX, ENH_VARIANT, W set
# (a scratch dir); exit code 0 = pass. Keep it short (< 10 min); GPU hooks only run in the cuda variant (check $ENH_VARIANT).
# Account rule: at most 6 jobs are submitted per call; keep the whole account <= ~90 jobs (squeue -u <user>).
set -euo pipefail
LANE="${1:?lane name}"; WT="${2:?worktree path}"; shift 2
VARIANTS="${*:-cpu cuda mpi}"
PSSH="${PSSH:-ssh}"
HERE="$(cd "$(dirname "$0")" && pwd)"
[[ "$LANE" =~ ^[a-z0-9_-]+$ ]] || { echo "lane name must match [a-z0-9_-]+"; exit 1; }
HEAD=$(git -C "$WT" rev-parse HEAD); DIRTY=""; [ -n "$(git -C "$WT" status --porcelain --untracked-files=no)" ] && DIRTY="-dirty"
echo "lane $LANE  worktree $WT  HEAD $HEAD$DIRTY  variants: $VARIANTS"
git -C "$WT" ls-files -z --cached --others --exclude-standard | tar -C "$WT" --null -T - -cf - 2>/dev/null \
  | "$PSSH" phx "rm -rf /scratch/$USER/oxdna_enh/src_lanes/$LANE && mkdir -p /scratch/$USER/oxdna_enh/src_lanes/$LANE && cd /scratch/$USER/oxdna_enh/src_lanes/$LANE && tar -xf - && echo $HEAD$DIRTY > COMMIT"
"$HERE/deploy_tools_to_phx.sh" > /dev/null
JOBS=""
for v in $VARIANTS; do
  case $v in cpu) G=""; BC=16;; cuda) G="--gres=gpu:1"; BC=16;; mpi) G=""; BC=16;; *) echo "unknown variant $v"; exit 1;; esac
  OUT=$("$PSSH" phx "bash -l -s" <<EOT
cd /scratch/$USER/oxdna_enh/tools
b=\$(sbatch --parsable -J enh_${LANE}_build_$v --export=ALL,ENH_LANE=$LANE build_phx_$v.sh)
t=\$(sbatch --parsable -J enh_${LANE}_$v --dependency=afterok:\$b --kill-on-invalid-dep=yes -c 8 $G --export=ALL,ENH_LANE=$LANE,VARIANT=$v smoke_phx.sh)
echo "$v build=\$b test=\$t"
EOT
)
  echo "$OUT"
done
echo "monitor: ssh phx 'squeue -u <user> -o \"%i %j %T %M\" | grep enh_${LANE}'   logs: /scratch/$USER/oxdna_enh/logs/"
