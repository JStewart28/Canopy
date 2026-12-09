#!/bin/bash
# Copies the three profiling drivers out of a build tree into a stage
# directory that run_opt_profile.flux reads, and records the commit they were
# built from. Staging decouples a queued job from later rebuilds of the tree.
#
#   stage_opt_profile.sh <build_dir> <stage_dir>
#
# <build_dir> is a profiling build (Canopy_ENABLE_PROFILING=ON, level 2) in
# which these targets are built:
#   make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay
# The commit is read from the git checkout that holds <build_dir>; a dirty
# src/ or examples/ is recorded too, so an uncommitted run is visible.
set -euo pipefail
build=$(cd "$1" && pwd)
stage=$2
mkdir -p "${stage}/bin"
for exe in examples/05_scaling_breakdown/scaling_breakdown \
           examples/05_scaling_breakdown/scaling_breakdown_ct \
           examples/06_maintain_replay/maintain_replay; do
    [ -x "${build}/${exe}" ] || { echo "missing ${build}/${exe}" >&2; exit 1; }
    cp -p "${build}/${exe}" "${stage}/bin/"
done
grep -E '^Canopy_ENABLE_PROFILING:|^Canopy_PROFILING_LEVEL:|^CMAKE_BUILD_TYPE:' \
    "${build}/CMakeCache.txt" > "${stage}/build_config.txt"
src=$(dirname "${build}")
if git -C "${src}" rev-parse HEAD > "${stage}/COMMIT" 2>/dev/null; then
    git -C "${src}" status --porcelain -- src examples > "${stage}/DIRTY"
elif [ -f "${src}/../COMMIT" ]; then
    cp "${src}/../COMMIT" "${stage}/COMMIT"   # git-archive tree (the baseline)
    : > "${stage}/DIRTY"
else
    echo "cannot determine the commit of ${build}" >&2; exit 1
fi
echo "staged $(cat "${stage}/COMMIT") into ${stage}"
[ -s "${stage}/DIRTY" ] && { echo "WARNING: uncommitted changes:"; cat "${stage}/DIRTY"; }
exit 0
