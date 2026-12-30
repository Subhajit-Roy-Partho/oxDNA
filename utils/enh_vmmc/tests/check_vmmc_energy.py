#!/usr/bin/env python3
"""Independent energy check of VMMC (lane VMMCUMB, gate G-RNA): the potential energy that VMMC tallies (energy.dat) at
saved frames must equal the energy of the same frame computed by the MD backend (interaction's own pair_interaction),
and the order-parameter bond count must equal the number of native pairs reported by the hb_list observable.
usage: check_vmmc_energy.py <oxDNA binary> <workdir with in (VMMC input), topology, conf, op, seq files> [nframes]"""
import os, subprocess, sys, re
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import confio

exe, wd = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
nfr = int(sys.argv[3]) if len(sys.argv) > 3 else 5
txt = open(os.path.join(wd, "in")).read()
txt = re.sub(r"^steps = .*$", "steps = %d" % (nfr * 4000), txt, flags=re.M)
txt = re.sub(r"^print_conf_interval = .*$", "print_conf_interval = 4000", txt, flags=re.M)
txt = re.sub(r"^print_energy_every = .*$", "print_energy_every = 4000", txt, flags=re.M)
txt = re.sub(r"^energy_file = .*$", "energy_file = chk_e.dat", txt, flags=re.M)
txt = re.sub(r"^trajectory_file = .*$", "trajectory_file = chk_t.dat", txt, flags=re.M)
txt += "\ndata_output_1 = {\nname = chk_hb.dat\nprint_every = 4000\ncol_1 = { type = hb_list\n cutoff = -0.1 }\n}\n"
open(os.path.join(wd, "in_chk"), "w").write(txt)
r = subprocess.run([exe, "in_chk"], cwd=wd, capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-300:]
e = np.loadtxt(os.path.join(wd, "chk_e.dat"))
top = re.search(r"^topology = (.*)$", txt, flags=re.M).group(1).strip()
N = confio.read_top(os.path.join(wd, top))[0]
frames = list(confio.iter_frames(os.path.join(wd, "chk_t.dat"), N))
# MD reference energy of every frame
base = re.sub(r"^sim_type = .*$", "sim_type = MD", txt, flags=re.M)
worst = 0.0
for k, fr in frames[:len(e) - 1]:        # the first saved frame is the state after the first interval (energy row k+1)
    confio.write_conf(os.path.join(wd, "fr.conf"), fr)
    md = re.sub(r"^conf_file = .*$", "conf_file = fr.conf", base, flags=re.M)
    md = re.sub(r"^steps = .*$", "steps = 1", md, flags=re.M)
    md = re.sub(r"^umbrella_sampling = .*$", "", md, flags=re.M)
    md = re.sub(r"^(op_file|weights_file|print_traj_hist_file|small_system|maxclust|check_ops_every|delta_translation|delta_rotation|check_energy_every|check_energy_threshold|equilibration_steps)\b.*$", "", md, flags=re.M)
    md = re.sub(r"data_output_\d = \{.*?\n\}\n", "", md, flags=re.S)
    md += "\nthermostat = john\ndt = 0.001\nnewtonian_steps = 103\ndiff_coeff = 2.5\nenergy_file = md_e.dat\nprint_energy_every = 1\ntrajectory_file = md_t.dat\nlastconf_file = md_last.dat\nrefresh_vel = 1\nverlet_skin = 0.5\n"
    md = re.sub(r"^print_conf_interval = .*$", "print_conf_interval = 1", md, flags=re.M)
    open(os.path.join(wd, "in_md"), "w").write(md)
    r = subprocess.run([exe, "in_md"], cwd=wd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-300:] + r.stderr[-300:]
    u_md = np.loadtxt(os.path.join(wd, "md_e.dat"), ndmin=2)[0, 1]
    d = abs(u_md - e[k + 1, 1])
    worst = max(worst, d)
    print("frame %d: VMMC U/N %.8f  MD U/N %.8f  diff %.2e" % (k, e[k + 1, 1], u_md, d))
# order parameter versus the hb_list observable (native pairs given by the OP file)
pairs = set()
for l in open(os.path.join(wd, re.search(r"^op_file = (.*)$", txt, flags=re.M).group(1).strip())):
    m = re.match(r"\s*pair\d+\s*=\s*(\d+)\s*,\s*(\d+)", l)
    if m: pairs.add((min(int(m.group(1)), int(m.group(2))), max(int(m.group(1)), int(m.group(2)))))
blocks = []
for l in open(os.path.join(wd, "chk_hb.dat")):
    if l.startswith("#"): blocks.append(set())
    elif l.strip():
        a, b = [int(x) for x in l.split()[:2]]; blocks[-1].add((min(a, b), max(a, b)))
cnt = [len(b & pairs) for b in blocks]
mism = sum(1 for c, st in zip(cnt, e[:, -2].astype(int)) if c != st)
print("hb_list native-pair count %s vs OP state %s: %d mismatches" % (cnt, e[:, -2].astype(int).tolist(), mism))
worst = worst if mism == 0 else 1.0
print("max |diff| = %.3e (tolerance 1e-5)  %s" % (worst, "PASS" if worst < 1e-5 else "FAIL"))
sys.exit(0 if worst < 1e-5 else 1)
