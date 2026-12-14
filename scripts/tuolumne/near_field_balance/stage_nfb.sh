#!/bin/bash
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
# Copies maintain_replay out of a build tree into a stage directory that
# run_nfb_replay.flux reads, and records the commit it was built from.
# Staging decouples a queued job from later rebuilds of the tree.
#
#   stage_nfb.sh <build_dir> <stage_dir>
#
# <build_dir> is a profiling build (Canopy_ENABLE_PROFILING=ON, level 2) in
# which `make -j 32 maintain_replay` has run. Writes <stage>/bin/maintain_replay,
# COMMIT (git rev-parse HEAD of the checkout holding <build_dir>), DIRTY
# (git status --porcelain -- src examples), build_config.txt and MD5.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 <build_dir> <stage_dir>" >&2; exit 2; }
build=$(cd "$1" && pwd)
stage=$2
exe=${build}/examples/06_maintain_replay/maintain_replay
[ -x "${exe}" ] || { echo "missing ${exe}" >&2; exit 1; }
mkdir -p "${stage}/bin"
cp -p "${exe}" "${stage}/bin/"
grep -E '^Canopy_ENABLE_PROFILING:|^Canopy_PROFILING_LEVEL:|^CMAKE_BUILD_TYPE:' \
    "${build}/CMakeCache.txt" > "${stage}/build_config.txt"
src=$(dirname "${build}")
git -C "${src}" rev-parse HEAD > "${stage}/COMMIT"
git -C "${src}" status --porcelain -- src examples > "${stage}/DIRTY"
md5sum "${stage}/bin/maintain_replay" | cut -d' ' -f1 > "${stage}/MD5"
echo "staged $(cat "${stage}/COMMIT") md5 $(cat "${stage}/MD5") into ${stage}"
[ -s "${stage}/DIRTY" ] && { echo "WARNING: uncommitted changes:"; cat "${stage}/DIRTY"; }
exit 0
