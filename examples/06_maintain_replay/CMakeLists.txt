############################################################################
# Copyright (c) 2025 by the Canopy authors                                 #
# All rights reserved.                                                     #
#                                                                          #
# This file is part of the Canopy library. Canopy is distributed under a   #
# BSD 3-clause license. For the licensing terms see the LICENSE file in    #
# the top-level directory.                                                 #
#                                                                          #
# SPDX-License-Identifier: BSD-3-Clause                                    #
############################################################################

# Profiling-only driver (scripts/tuolumne/run_maintain_replay.flux). Not a
# CTest test: it reads a recorded trajectory from a path CI does not have.
if(Canopy_ENABLE_PROFILING)
  add_executable(maintain_replay maintain_replay.cpp)
  target_link_libraries(maintain_replay Canopy)
  target_include_directories(maintain_replay PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../common)
endif()
