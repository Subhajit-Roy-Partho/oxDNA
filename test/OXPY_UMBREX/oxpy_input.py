# Test of the oxpy MutualTrap binding: the distance restraint of the end-to-end distance of a ssDNA 15-mer is moved from Python between two
# calls of OxpyManager.run() (two-entry symmetric trap, window exchange style) and the distance must follow the new r0.
# Writes offsets.dat with |<d> - r0| for three (r0, stiff) settings; oxpy_compare requires them to be small.
import numpy as np
import oxpy

P, Q = 0, 14
settings = [(5.0, 5.0), (5.4, 5.0), (4.8, 6.0)]   # (r0, stiff) in simulation units, kT = 0.1; jumps of r0 are kept small: window spacing in production is <= 0.5 su


def trap_text(r0, k):
    out = ""
    for a, b in ((P, Q), (Q, P)):
        out += "{\ntype = mutual_trap\ngroup_name = umbrex\nparticle = %d\nref_particle = %d\nstiff = %g\nr0 = %g\nPBC = 0\nrate = 0\n}\n" % (a, b, k, r0)
    return out


with open("trap_forces.dat", "w") as f:
    f.write(trap_text(*settings[0]))

with oxpy.Context():
    inp = oxpy.InputFile()
    inp.init_from_filename("input")
    manager = oxpy.OxpyManager(inp)
    ci = manager.config_info()
    traps = [f for f in ci.forces if f.group_name == "umbrex"]
    assert len(traps) == 2, "expected the two entries of the symmetric trap"
    assert all(isinstance(t, oxpy.core.forces.MutualTrap) for t in traps), "forces are not downcast to MutualTrap"
    assert sorted(t.particle_id for t in traps) == [P, Q] and sorted(t.ref_particle_id for t in traps) == [P, Q]
    parts = ci.particles()
    offsets = []
    for r0, k in settings:
        for t in traps:
            t.r0, t.stiff, t.rate, t.stiff_rate = r0, k, 0.0, 0.0
        assert all(abs(t.r0 - r0) < 1e-12 and abs(t.stiff - k) < 1e-12 for t in traps)
        manager.run(40000, False)  # relax into the new window
        d = []
        for _ in range(60):
            manager.run(2000, False)
            d.append(np.linalg.norm(np.asarray(parts[Q].pos) - np.asarray(parts[P].pos)))
        offsets.append(abs(float(np.mean(d)) - r0))
    with open("offsets.dat", "w") as f:
        for i, o in enumerate(offsets):
            f.write("%d %.6f\n" % (i, o))
    del manager
