#!/usr/bin/env python3
"""
Rungs L2/L3 of PROTOCOL_umbrex.md: RNA2 systems restrained on the distance of one nucleotide pair, windows exchanged with oxDNA_umbrex.
Writes the four sets A1 A2 B1 B2 (inputs for oxDNA_umbrex and seeds from a frame pool of the R2 review data): pool A = final configurations of the native-start runs
(docked / folded side), pool B = of the unfolded-start runs (undocked side); window j takes the pool member whose restrained distance is nearest its centre (A1, B1)
or the second nearest (A2, B2). Files are copied unchanged and listed with their md5 in seeds_<set>/seeds.tsv.

    make_rna_rung.py --system 1KIS|1KIS_joint|1L2X|2KOC OUTDIR POOLDIR --top sim.top --params rna_sequence_dependent_parameters.txt [--blocks 9200]
                     [--centers c0,c1,... --stiffs k0,k1,...]     (override the protocol windows, for a dated amendment)
POOLDIR = .../R2_trap/data/umb. Energies in simulation units (kT = T / 3000).
"""
import argparse, glob, os, shutil, subprocess, sys

SYSTEMS = {
    "1KIS": dict(pair=(7, 24), start=1.2, step=1.0, n=16, k_kT=1.5, pool_a="1KIS_stock_native*", pool_b="1KIS_stock_unfolded*",
                 monitors=["kiss pair_count pairs=5:26,6:25,7:24,8:23,9:22,10:21",
                           "stem pair_count pairs=0:15,1:14,2:13,3:12,4:11,16:31,17:30,18:29,19:28,20:27",
                           "kiss_mean mean_distance pairs=5:26,6:25,7:24,8:23,9:22,10:21"]),
    # joint restraint of the six kissing pairs (PROTOCOL A8): U_w = k_w sum_i (d_i - c_w)^2 / 2, windows 1.2-4.2 (step 0.5, 1 kT/su^2 per pair) and 5.2-13.2 (step 1.0, 0.25 kT/su^2)
    "1KIS_joint": dict(pairs=[(5, 26), (6, 25), (7, 24), (8, 23), (9, 22), (10, 21)], pair=(7, 24),
                       centers=[1.2 + 0.5 * j for j in range(7)] + [5.2 + 1.0 * j for j in range(9)], k_kT=[1.0] * 7 + [0.25] * 9,
                       pool_a="1KIS_stock_native*", pool_b="1KIS_stock_unfolded*",
                       monitors=["kiss pair_count pairs=5:26,6:25,7:24,8:23,9:22,10:21",
                                 "stem pair_count pairs=0:15,1:14,2:13,3:12,4:11,16:31,17:30,18:29,19:28,20:27"]),
    "1L2X": dict(pair=(9, 25), start=1.2, step=1.0, n=10, k_kT=1.5, pool_a="1L2X_v11_native*", pool_b="1L2X_v11_unfolded*",
                 monitors=["s1 pair_count pairs=1:16,2:15,3:14,4:13,5:12",
                           "s2 pair_count pairs=8:26,9:25,10:24"]),
    # UUCG tetraloop hairpin 2KOC (14 nt, new-style topology from oat PDB_oxDNA, relaxed with min + MD): restrain the terminal pair 0-13, the 5 PDB stem pairs are monitored.
    # Pools: frames of an unbiased 310 K run from the relaxed fixture (A, folded side) and of a 400 K run (B, melted side), split by split_traj.py into POOLDIR/2KOC_A|B/rep_*/conf.dat
    "2KOC": dict(pair=(0, 13), start=1.2, step=1.0, n=10, k_kT=1.5, pool_a="2KOC_A", pool_b="2KOC_B",
                 monitors=["stem pair_count pairs=0:13,1:12,2:11,3:10,4:9"]),
}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--system", required=True, choices=sorted(SYSTEMS))
ap.add_argument("outdir"); ap.add_argument("pooldir"); ap.add_argument("--top", required=True); ap.add_argument("--params", required=True)
ap.add_argument("--blocks", type=int, default=9200); ap.add_argument("--equil", type=int, default=200); ap.add_argument("--backend", default="CPU")
ap.add_argument("--centers", default=None); ap.add_argument("--stiffs", default=None)
ap.add_argument("--ramp", type=int, default=0, help="umbrex_ramp_blocks: move the restraint centre from the seed distance to the window centre during the first n blocks (<= --equil)")
ap.add_argument("--block-steps", type=int, default=2000); ap.add_argument("--sets", default="A1,A2,B1,B2")
a = ap.parse_args()
S = SYSTEMS[a.system]
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.outdir, exist_ok=True)
shutil.copy(a.top, os.path.join(a.outdir, "sim.top")); shutil.copy(a.params, os.path.join(a.outdir, "rna_sequence_dependent_parameters.txt"))
kT = 310.15 / 3000.0
if "centers" in S:
    centers = a.centers or ",".join("%.1f" % c for c in S["centers"])
    stiffs = a.stiffs or ",".join("%.5f" % (k * kT) for k in S["k_kT"])
else:
    centers = a.centers or ",".join("%.1f" % (S["start"] + j * S["step"]) for j in range(S["n"]))
    stiffs = a.stiffs or "%.5f" % (S["k_kT"] * kT)
pair_args = ["--pairs", ",".join("%d:%d" % p for p in S["pairs"])] if "pairs" in S else ["--pair", str(S["pair"][0]), str(S["pair"][1])]
pair_keys = "umbrex_pairs = %s" % ", ".join("%d:%d" % p for p in S["pairs"]) if "pairs" in S else "umbrex_pair = %d, %d" % S["pair"]
pools = {"A": sorted(glob.glob(os.path.join(a.pooldir, S["pool_a"], "rep_*/conf.dat"))), "B": sorted(glob.glob(os.path.join(a.pooldir, S["pool_b"], "rep_*/conf.dat")))}
specs = {"A1": ("A", 1, 101), "A2": ("A", 2, 102), "B1": ("B", 1, 201), "B2": ("B", 2, 202)}
for name in a.sets.split(","):
    side, rank, seed = specs[name]
    sd = os.path.join(a.outdir, "seeds_" + name)
    subprocess.check_call([sys.executable, os.path.join(here, "make_pool_seeds.py")] + pair_args + ["--centers", centers, "--outdir", sd, "--rank", str(rank)] + pools[side], stdout=subprocess.DEVNULL)
    mons = "".join("umbrex_monitor_%d = %s\n" % (i + 1, m) for i, m in enumerate(S["monitors"]))
    open(os.path.join(a.outdir, "input_" + name), "w").write("""backend = %s
%ssim_type = MD
interaction_type = RNA2
salt_concentration = 0.125
use_average_seq = false
seq_dep_file = rna_sequence_dependent_parameters.txt
mismatch_repulsion = false
T = 310.15K
thermostat = john
newtonian_steps = 103
diff_coeff = 2.5
dt = 0.005
verlet_skin = 0.05
topology = sim.top
conf_file = seeds_%s/conf_0.dat
trajectory_file = trajectory.dat
energy_file = energy.dat
refresh_vel = 1
no_stdout_energy = 1
restart_step_counter = 1
print_conf_interval = 200000
print_energy_every = 1000000000
time_scale = linear
%s
umbrex_pbc = true
umbrex_centers = %s
umbrex_stiff = %s
umbrex_block_steps = %d
umbrex_blocks = %d
umbrex_equil_blocks = %d
%sumbrex_seed = %d
umbrex_rule = metropolis
umbrex_ckpt_every = 100
umbrex_outdir = out_%s
umbrex_seed_conf = seeds_%s/conf_%%d.dat
umbrex_log_energy = true
%s""" % (a.backend, "CUDA_list = verlet\nCUDA_sort_every = 0\n" if a.backend == "CUDA" else "", name, pair_keys,
         ", ".join(centers.split(",")), ", ".join(stiffs.split(",")), a.block_steps, a.blocks, a.equil, "umbrex_ramp_blocks = %d\n" % a.ramp if a.ramp else "", seed, name, name, mons))
print("wrote", a.outdir, "windows", len(centers.split(",")))
