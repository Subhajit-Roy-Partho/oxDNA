#!/bin/bash
# Restartable direct reference run of the hairpin: 10 segments of 2e7 steps, fresh velocities at every segment.
# usage: direct_run.sh <rundir> <seed> <start.conf> [temp_K=340] [segments=10] [steps=20000000] [print=10000]
set -u
D=$1; SEED=$2; START=$3; T=${4:-340}; NSEG=${5:-10}; STEPS=${6:-20000000}; PRINT=${7:-10000}
B=${OXDNA:-<REMOTE_HOME>/oxdna_enh_recon/build_cpu/bin/oxDNA}
HERE=$(cd "$(dirname "$0")" && pwd)
TEMPLATE=${TEMPLATE:-$HERE/template_md.in}                       # override for other systems
FILES=${FILES:-"$HERE/initial.top $HERE/op_stem.txt"}              # files copied to every segment directory
mkdir -p "$D"; cp "$START" "$D/start.conf"
for ((s=0; s<NSEG; s++)); do
  S=$D/seg$s
  [ -f "$S/done" ] && continue
  rm -rf "$S"; mkdir -p "$S"; cp $FILES "$S/"
  if [ $s -eq 0 ]; then CONF=../start.conf; else CONF=../seg$((s-1))/last_conf.dat; fi
  sed "s/@SEED@/$((SEED*100+s))/;s/@STEPS@/$STEPS/;s#@CONF@#$CONF#;s/@TEMP@/${T}K/;s/@PRINT@/$PRINT/" "$TEMPLATE" > "$S/input"
  (cd "$S" && nice -n 19 "$B" input > out.txt 2>&1) && touch "$S/done" || { echo "segment $s failed in $D" >&2; exit 1; }
done
