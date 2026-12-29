/**
 * @file oxDNA_msm.cpp
 *
 * oxDNA_msm: Markov state models from many short oxDNA runs, and the adaptive sampling driver
 * that produces such runs. No Python at run time.
 *
 *   oxDNA_msm input_file          (mode = analyse | adaptive | selftest, see docs/source/msm.md)
 *   oxDNA_msm --selftest          (built-in known-answer tests with negative controls)
 */
#include "defs.h"
#include "MSM/MSMTool.h"
#include "Utilities/Logger.h"
#include "Utilities/oxDNAException.h"
#include "Utilities/parse_input/parse_input.h"

#include <cstring>
#include <iostream>

int main(int argc, char *argv[]) {
	try {
		Logger::init();
		if(argc == 2 && !strcmp(argv[1], "--selftest")) {
			return msm::run_selftest();
		}
		if(argc < 2) {
			throw oxDNAException("Usage is '%s input_file' or '%s --selftest'", argv[0], argv[0]);
		}
		input_file input(true);
		input.init_from_command_line_args(argc, argv);
		return msm::run_tool(input);
	}
	catch(oxDNAException &e) {
		std::cerr << "ERROR: " << e.what() << std::endl;
		return 1;
	}
}
