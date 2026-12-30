#!/usr/bin/env python3
"""Write vmmc_farm campaign files for B3 (validation round and production) -- glue only."""
import sys
kind = sys.argv[1]            # valid | prod
temps = [int(t) for t in sys.argv[2].split(",")]
sides = {"folded": "start_folded.conf", "unfolded": "start_unfolded.conf"}
if kind == "valid":
    nsteps, chunk, seeds, equil = 500000, 500000, [1, 2], 0
else:
    nsteps, chunk, seeds, equil = int(float(sys.argv[3])), 2000000, [11, 12, 13], 2000000
out = ["oxdna = <REMOTE_HOME>/oxdna_enh_recon/build_cpu/bin/oxDNA", "workers = %s" % (sys.argv[4] if len(sys.argv) > 4 else 8),
       "chunk_steps = %d" % chunk, "print_every = 500", "check_every = 5000", "print_conf_interval = 500000",
       "base.interaction_type = DNA", "base.delta_translation = 0.22", "base.delta_rotation = 0.22", "base.verlet_skin = 1.0",
       "base.small_system = 1", "base.use_average_seq = 0", "base.check_energy_every = 100000", "base.check_energy_threshold = 1e-4",
       "file.topology = hairpin18.top", "file.op_file = op.txt", "file.seq_dep_file = seq.txt"]
for T in temps:
    for side, conf in sides.items():
        for sd in seeds:
            out.append("run = %s/T%d_%s_s%d %dC %d %s weights_T%d.txt %s %d %d" % (kind, T, side, sd, T, sd, conf, T, side, nsteps, equil))
print("\n".join(out))
