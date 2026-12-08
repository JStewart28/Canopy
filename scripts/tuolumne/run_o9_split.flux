#!/bin/bash
# flux: --job-name=canopy-cprof-o9-split
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=20
# flux: --output={{name}}.{{jobid}}.log
# flux: -q pdebug
#
# Copyright (c) 2025 by the Canopy authors
# SPDX-License-Identifier: BSD-3-Clause
#
# canopy_profiling O9 (beatnik tasks/canopy_profiling.md), step 1: split stage
# 3 of build_interaction_list_device() into its three parts (the
# ilist_s3_classify_shard, ilist_s3_merge and ilist_s3_remap timers) before
# choosing the candidate. Runs CartesianTaylorSolve.matchesDirectSumThetaRef
# (CartesianTaylorBasis, p 3, theta 0.3, ncrit 8, 8640 particles: the nearest
# Canopy fixture to the Beatnik SMS) on HIP at np 1 and 4 with the SMS's host
# threading, 24 cores per rank and OMP_NUM_THREADS=24, and prints the
# interaction-list timing tables Canopy's level-2 build emits on every solve.
# A measurement, not a test: the pass/fail of the case is reported, not
# required.
#
# Usage (from the canopy checkout):
#   jobid=$(flux batch scripts/tuolumne/run_o9_split.flux)
#   flux job status "$jobid"; echo "status rc=$?"

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/spack_envs/tuolumne_beatnik/canopy
CANOPY_BUILD=${CANOPY_SRC}/build-profiling
EXE=${CANOPY_BUILD}/tests/Canopy_Test_CartesianTaylorSolve_MPI_HIP

export OMP_NUM_THREADS=24
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
export MPICH_GPU_SUPPORT_ENABLED=1 GTL_HSA_VSMSG_CUTOFF_SIZE=4096 \
    FI_CXI_ATS=0 HSA_XNACK=1 MPICH_SMP_SINGLE_COPY_MODE=NONE

# Cray static-TLS workaround (see systems/tuolumne/claude.md). Required for
# every Canopy binary on Tuolumne.
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000

echo "=== provenance ==="
echo "submit: flux batch scripts/tuolumne/run_o9_split.flux $*"
echo "jobid: $(flux job id --to=f58 "$(flux getattr jobid 2>/dev/null)" 2>/dev/null || echo unknown)"
echo "host: $(hostname)"
spack env status
echo "compiler: $(CC --version 2>&1 | head -2 | tr '\n' ' ')"
echo "git HEAD: $(git -C ${CANOPY_SRC} rev-parse HEAD)"
echo "git status (porcelain):"
git -C ${CANOPY_SRC} status --porcelain
echo "build: ${CANOPY_BUILD}"
grep -E '^Canopy_ENABLE_PROFILING:|^Canopy_PROFILING_LEVEL:' \
    ${CANOPY_BUILD}/CMakeCache.txt
echo "binary: $(basename ${EXE}) $(stat -c '%y' ${EXE})"
echo "=================="

cd ${CANOPY_BUILD}

rc=0
for np in 1 4; do
    echo "### O9 split: CartesianTaylorSolve HIP np ${np} ###"
    flux run --ntasks=${np} --nodes=1 --exclusive --gpus-per-task=1 \
        --cores-per-task=24 --setopt=mpibind=verbose:1 -t 8m \
        "${EXE}" --gtest_filter='CartesianTaylorSolve.matchesDirectSumThetaRef'
    r=$?
    echo "### O9 split: np ${np} rc=${r} ###"
    [ ${r} -eq 0 ] || rc=1
done
echo "### overall rc=${rc} ###"
exit ${rc}
