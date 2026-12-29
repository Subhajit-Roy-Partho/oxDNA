/**
 * @file MSMTool.h
 *
 * Entry points of the oxDNA_msm executable: `analyse` (MSM analysis of a set of short runs),
 * `adaptive` (adaptive sampling campaign) and `selftest` (built-in known-answer tests with
 * negative controls). The options are documented in docs/source/msm.md.
 */
#ifndef MSM_MSMTOOL_H_
#define MSM_MSMTOOL_H_

#include "../Utilities/parse_input/parse_input.h"

namespace msm {

int run_tool(input_file &input);
int run_selftest();

}

#endif /* MSM_MSMTOOL_H_ */
