#!/usr/bin/env python3
"""Campaign for the {0,1} link window (A1 pre-production): weights w(0)=1, w(1)=R, others 0; starts in state 0 and in state 1.
usage: make_link_campaign.py T nsteps R1,R2,... > camp_link_T72.txt   (glue only)"""
import sys
T, nsteps, Rs = int(sys.argv[1]), int(float(sys.argv[2])), [float(x) for x in sys.argv[3].split(",")]
out = ["oxdna = <REMOTE_HOME>/oxdna_enh_recon/build_cpu/bin/oxDNA", "workers = 8", "chunk_steps = 2000000", "print_every = 500",
       "check_every = 50000", "print_conf_interval = 2000000", "base.interaction_type = DNA", "base.delta_translation = 0.22",
       "base.delta_rotation = 0.22", "base.verlet_skin = 1.0", "base.small_system = 1", "base.use_average_seq = 0",
       "file.topology = duplex8.top", "file.op_file = op.txt", "file.seq_dep_file = seq.txt"]
for R in Rs:
    wf = "link_w_R%g.txt" % R
    open(wf, "w").write("".join("%d %s\n" % (s, "1.0" if s == 0 else (("%g" % R) if s == 1 else "0.0")) for s in range(9)))
    for side, conf in (("s0", "start_dissoc.conf"), ("s1", "pools/T%d/up/f0001_s1.conf" % T)):
        out.append("run = link/T%d_R%g_%s %dC %d %s %s %s %d 0" % (T, R, side, T, 21 + int(R) % 7, conf, wf, side, nsteps))
print("\n".join(out))
