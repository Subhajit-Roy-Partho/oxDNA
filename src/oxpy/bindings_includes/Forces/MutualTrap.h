/*
 * MutualTrap.h
 *
 * oxpy bindings of the mutual_trap external force. They make it possible to move a distance restraint
 * (for instance a harmonic umbrella-sampling window) from Python between two calls of OxpyManager.run().
 */

#ifndef OXPY_BINDINGS_INCLUDES_FORCES_MUTUALTRAP_H_
#define OXPY_BINDINGS_INCLUDES_FORCES_MUTUALTRAP_H_

#include "../../python_defs.h"

#include <Forces/MutualTrap.h>
#include <Particles/BaseParticle.h>

void export_MutualTrap(py::module &m) {
	py::class_<MutualTrap, BaseForce, std::shared_ptr<MutualTrap>> force(m, "MutualTrap", R"pbdoc(
A harmonic force that pulls one particle towards a reference particle so that their distance approaches :attr:`r0`.
The force acts on the particle given by `particle` in the external forces file only: the reference particle feels nothing.
To restrain the distance of a pair of particles with a conservative force, always create **two** entries with the roles of
the two particles exchanged and the same `stiff` and `r0` (this is what the helpers in `examples/OXPY_UMBREX` do).
A single, one-sided entry is not a valid restraint in the MC and VMMC backends (it is mis-weighted there), and is
non-conservative in MD.

The energy of the pair restraint, as a function of the distance :math:`d` of the two particles, is
:math:`\frac{1}{2} k (d - r_0)^2` (counted once; the value printed by the `force_energy` observable counts it twice when both entries are present).

The properties can be changed while a simulation is paused; on CUDA the new values are copied to the GPU at the beginning of the next :meth:`~oxpy.core.OxpyManager.run`.
)pbdoc");

	force.def_readwrite("r0", &MutualTrap::_r0, R"pbdoc(
The equilibrium distance of the trap (in simulation units). The distance used by the force at a given time step is `r0 + rate * step`.
)pbdoc");

	force.def_readwrite("rate", &MutualTrap::_rate, R"pbdoc(
The change of :attr:`r0` per time step (0 by default). It must be 0 when the trap is moved by hand from Python, otherwise the equilibrium distance depends on the absolute time step.
)pbdoc");

	force.def_readwrite("stiff", &MutualTrap::_stiff, R"pbdoc(
The stiffness of the trap, :math:`k` in :math:`\frac{1}{2} k (d - r_0)^2`, in simulation units.
)pbdoc");

	force.def_readwrite("stiff_rate", &MutualTrap::_stiff_rate, R"pbdoc(
The change of :attr:`stiff` per time step (0 by default).
)pbdoc");

	force.def_readwrite("PBC", &MutualTrap::PBC, R"pbdoc(
If True the distance between the two particles is computed with the minimum image convention.
)pbdoc");

	force.def_property("ref_particle",
		[](MutualTrap &f) { return f._p_ptr; },
		[](MutualTrap &f, BaseParticle *p) {
			if(p == nullptr) {
				throw oxDNAException("MutualTrap.ref_particle cannot be None");
			}
			f._p_ptr = p;
		},
		py::return_value_policy::reference,
		R"pbdoc(
The reference particle (:class:`~oxpy.core.BaseParticle`) towards which the force pulls. Reassign it to move the restraint to another particle.
Note that, with the two-entry convention, the same change has to be made on the mirror entry.
)pbdoc");

	force.def_property_readonly("particle_id", &MutualTrap::particle_id, R"pbdoc(
The index of the particle the force acts on.
)pbdoc");

	force.def_property_readonly("ref_particle_id", [](MutualTrap &f) { return f._p_ptr->index; }, R"pbdoc(
The index of the current reference particle (it follows a reassignment of :attr:`ref_particle`).
)pbdoc");
}

#endif /* OXPY_BINDINGS_INCLUDES_FORCES_MUTUALTRAP_H_ */
