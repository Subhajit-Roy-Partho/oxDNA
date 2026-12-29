/**
 * @file    oxDNA_umbrex.cpp
 * @brief   Main of oxDNA_umbrex: replica-exchange umbrella sampling, one MPI rank per window (see Managers/UmbrellaExchangeManager.h).
 *          Run as `mpirun -n <number of windows> oxDNA_umbrex input_file`.
 */

#include <mpi.h>

#include "defs.h"
#include "Managers/UmbrellaExchangeManager.h"
#include "Utilities/Timings.h"
#include "Utilities/Utils.h"
#include "Utilities/oxDNAException.h"

int main(int argc, char *argv[]) {
	Logger::init();
	MPI_Init(&argc, &argv);
	int rank;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	if(rank != 0) Logger::instance()->disable_log();

	try {
		TimingManager::init();
		if(argc < 2) throw oxDNAException("Usage is '%s input_file'", argv[0]);
		if(!strcmp(argv[1], "-v")) {
			printf("oxDNA %s, umbrella exchange\n", RELEASE);
			MPI_Finalize();
			return 0;
		}

		input_file input(true);
		input.init_from_command_line_args(argc, argv);

		UmbrellaExchangeManager sim(input);
		sim.load_options();
		MPI_Barrier(MPI_COMM_WORLD);
		sim.init();
		MPI_Barrier(MPI_COMM_WORLD);

		OX_LOG(Logger::LOG_INFO, "RELEASE: %s", RELEASE);
		OX_LOG(Logger::LOG_INFO, "GIT COMMIT: %s", GIT_COMMIT);
		sim.run();
		MPI_Barrier(MPI_COMM_WORLD);
		OX_LOG(Logger::LOG_INFO, "END OF THE SIMULATION, everything went OK!");
	}
	catch(oxDNAException &e) {
		// a failed rank must not leave the others waiting in a collective call
		fprintf(stderr, "rank %d: %s\n", rank, e.what());
		MPI_Abort(MPI_COMM_WORLD, 1);
		return 1;
	}

	TimingManager::clear();
	MPI_Finalize();
	return 0;
}
