# Stand-alone tools of the VMMC umbrella lane: no dependency on the oxDNA library, C++17, no Python at run time.
#   vmmc_wham : WHAM/MBAR, bootstrap and gate evaluation for VMMC umbrella series
#   vmmc_farm : restartable, core-pinned process farm for chunked VMMC runs; make-op / make-weights helpers
add_executable(vmmc_wham vmmc_wham.cpp)
add_executable(vmmc_farm vmmc_farm.cpp)
set_target_properties(vmmc_wham vmmc_farm PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
