#!/bin/bash
# Copies the profiling drivers out of a build tree into a stage directory
# that run_opt_profile.flux and run_scale_profile.flux read, and records the
# commit they were built from. Staging decouples a queued job from later
# rebuilds of the tree.
#
#   stage_opt_profile.sh <build_dir> <stage_dir> [driver ...]
#
# The drivers are any of scaling_breakdown, scaling_breakdown_ct and
# maintain_replay; with none named, all three are staged. <build_dir> is a
# profiling build (Canopy_ENABLE_PROFILING=ON, level 2) in which the named
# targets are built, e.g.
#   make -j 32 scaling_breakdown scaling_breakdown_ct maintain_replay
# The commit is read from the git checkout that holds <build_dir>; a dirty
# src/ or examples/ is recorded too, so an uncommitted run is visible.
set -euo pipefail
build=$(cd "$1" && pwd)
stage=$2
shift 2
drivers=( "$@" )
[ ${#drivers[@]} -eq 0 ] && drivers=( scaling_breakdown scaling_breakdown_ct maintain_replay )
mkdir -p "${stage}/bin"
for d in "${drivers[@]}"; do
    case ${d} in
        scaling_breakdown|scaling_breakdown_ct) exe=examples/05_scaling_breakdown/${d} ;;
        maintain_replay) exe=examples/06_maintain_replay/${d} ;;
        *) echo "unknown driver ${d}" >&2; exit 1 ;;
    esac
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
echo "staged ${drivers[*]} at $(cat "${stage}/COMMIT") into ${stage}"
[ -s "${stage}/DIRTY" ] && { echo "WARNING: uncommitted changes:"; cat "${stage}/DIRTY"; }
exit 0
