#!/bin/bash
# flux: --job-name=canopy-oem-o2-threads
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=10m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-exact-maintain/build-tuolumne/{{name}}.{{jobid}}.log
#
# SPDX-License-Identifier: BSD-3-Clause
#
# tasks/opt-exact-maintain.md O2 step 6: the indexed-vs-legacy plan tests on
# the HIP binary with 8 OpenMP threads per rank (ctest pins 1), at N = 1 and 4,
# one APU per rank.

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-exact-maintain
CANOPY_BUILD=${CANOPY_SRC}/build-tuolumne
BIN=${CANOPY_BUILD}/tests/Canopy_Test_CommunicationPlan_MPI_HIP

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000

export MPICH_GPU_SUPPORT_ENABLED=1
export GTL_HSA_VSMSG_CUTOFF_SIZE=4096
export FI_CXI_ATS=0
export HSA_XNACK=1
export MPICH_SMP_SINGLE_COPY_MODE=NONE
export OMP_NUM_THREADS=8

JOBID=$(flux job id --to=f58 "$(flux getattr jobid 2>/dev/null)" 2>/dev/null || echo unknown)

echo "=== provenance ==="
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
spack env status
CC --version | head -n 3
echo "git HEAD: $(git -C ${CANOPY_SRC} rev-parse HEAD)"
git -C ${CANOPY_SRC} status --porcelain -- src examples tests
echo "binary: ${BIN} $(stat -c '%y' ${BIN}) md5 $(md5sum ${BIN} | cut -d' ' -f1)"
echo "OMP_NUM_THREADS=${OMP_NUM_THREADS}"
echo "=================="

cd ${CANOPY_BUILD}
rc_all=0
for N in 1 4; do
    echo "=== N=${N} ==="
    flux run --ntasks=${N} --nodes=1 --exclusive --gpus-per-task=1 \
        --cores-per-task=8 ${BIN} --gtest_filter='*IndexedMatchesLegacy*'
    rc=$?
    echo "N=${N} rc=${rc}"
    [ ${rc} -ne 0 ] && rc_all=1
done
exit ${rc_all}
