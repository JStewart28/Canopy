#!/bin/bash
# flux: --job-name=canopy-ctest-swt-t1
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=30m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-solve-work-trim/build-tuolumne/{{name}}.{{jobid}}.log
#
# Copyright (c) 2025 by the Canopy authors. All rights reserved.
# This file is part of the Canopy library. Canopy is distributed under a
# BSD 3-clause license. For the licensing terms see the LICENSE file in the
# top-level directory.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# T1 of tasks/solve-work-trim.md, exit criterion: LaplaceSolve,
# CartesianTaylorSolve and P2P at SERIAL np 1-6, then LaplaceSolve and
# CartesianTaylorSolve at HIP np 1-4. The rank-to-GPU binding is the ctest
# registration's (run_cmake_tuolumne.sh).

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-solve-work-trim
CANOPY_BUILD=${CANOPY_SRC}/build-tuolumne

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
# Cray static-TLS workaround (systems/tuolumne/claude.md).
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000
export MPICH_GPU_SUPPORT_ENABLED=1
export GTL_HSA_VSMSG_CUTOFF_SIZE=4096
export FI_CXI_ATS=0
export HSA_XNACK=1
export MPICH_SMP_SINGLE_COPY_MODE=NONE
export OMP_NUM_THREADS=8

REGEX_SERIAL='^Canopy_Test_(LaplaceSolve|CartesianTaylorSolve|P2P)_MPI_SERIAL_np_[1-6]$'
REGEX_HIP='^Canopy_Test_(LaplaceSolve|CartesianTaylorSolve)_MPI_HIP_np_[1-4]$'

echo "=== provenance ==="
echo "host: $(hostname)"
spack env status
CC --version | head -n 3
echo "git HEAD: $(git -C ${CANOPY_SRC} rev-parse HEAD)"
git -C ${CANOPY_SRC} status --porcelain -- src tests
for b in Canopy_Test_LaplaceSolve_MPI_SERIAL Canopy_Test_CartesianTaylorSolve_MPI_SERIAL \
         Canopy_Test_P2P_MPI_SERIAL \
         Canopy_Test_LaplaceSolve_MPI_HIP Canopy_Test_CartesianTaylorSolve_MPI_HIP; do
    f=$(find ${CANOPY_BUILD}/tests -maxdepth 2 -name "$b" -type f | head -n 1)
    echo "binary: ${f} $(stat -c '%y' ${f}) md5 $(md5sum ${f} | cut -d' ' -f1)"
done
echo "command: ctest --output-on-failure -R '${REGEX_SERIAL}'"
echo "command: ctest --output-on-failure -R '${REGEX_HIP}'"
echo "=================="

cd ${CANOPY_BUILD}
JOBID=$(flux getattr jobid 2>/dev/null)
JOBID=${JOBID:-${FLUX_JOB_ID:-nojobid}}
# Each phase's full test output is kept beside this log, and its per-case
# results for the cases T1 gates on are echoed here.
show_cases() {
    grep -E "solveOutputsSelectWork|bitForBitArtifacts|solve_outputs|^[0-9]+/[0-9]+ Test" "$1"
}
ctest --output-on-failure -R "${REGEX_SERIAL}"
rc_serial=$?
cp Testing/Temporary/LastTest.log swt_T1_serial.${JOBID}.LastTest.log
show_cases swt_T1_serial.${JOBID}.LastTest.log
ctest --output-on-failure -R "${REGEX_HIP}"
rc_hip=$?
cp Testing/Temporary/LastTest.log swt_T1_hip.${JOBID}.LastTest.log
show_cases swt_T1_hip.${JOBID}.LastTest.log
echo "rc_serial=${rc_serial} rc_hip=${rc_hip}"
if [ ${rc_serial} -ne 0 ] || [ ${rc_hip} -ne 0 ]; then
    exit 1
fi
exit 0
