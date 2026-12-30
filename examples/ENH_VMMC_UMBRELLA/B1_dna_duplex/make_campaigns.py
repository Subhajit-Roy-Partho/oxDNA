#!/usr/bin/env python3
"""Write a vmmc_farm campaign for B1 (glue only): make_campaigns.py prod 72 3e7 6 > camp_prod_T72.txt"""
import sys
kind, T, nsteps, workers = sys.argv[1], int(sys.argv[2]), int(float(sys.argv[3])), sys.argv[4]
sides = {"assoc": "start_assoc.conf", "dissoc": "start_dissoc.conf"}
out = ["oxdna = <REMOTE_HOME>/oxdna_enh_recon/build_cpu/bin/oxDNA", "workers = %s" % workers, "chunk_steps = 2000000",
       "print_every = 500", "check_every = 5000", "print_conf_interval = 500000",
       "base.interaction_type = DNA", "base.delta_translation = 0.22", "base.delta_rotation = 0.22", "base.verlet_skin = 1.0",
       "base.small_system = 1", "base.use_average_seq = 0", "base.check_energy_every = 100000", "base.check_energy_threshold = 1e-4",
       "file.topology = duplex8.top", "file.op_file = op.txt", "file.seq_dep_file = seq.txt"]
for side, conf in sides.items():
    for sd in (11, 12, 13):
        out.append("run = %s/T%d_%s_s%d %dC %d %s weights_T%d.txt %s %d 2000000" % (kind, T, side, sd, T, sd, conf, T, side, nsteps))
print("\n".join(out))
