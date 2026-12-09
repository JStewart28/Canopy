#!/bin/bash
# flux: --job-name=canopy-ctest-cheap-sweep
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=40m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy/build-tuolumne/{{name}}.{{jobid}}.log
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Sweep of tasks/cheap-maintain.md: the feature's full test tier, the union of
# every task's gate stems. SERIAL at np 1-6, then HIP at np 1-4, one after the
# other so the two ctest runs never share Testing/Temporary/LastTest.log.
# Submit from the canopy checkout.

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy
CANOPY_BUILD=${CANOPY_SRC}/build-tuolumne

STEMS='CartesianTaylorSolve|CommunicationPlan|DownwardSweep|MultiSolve|TreeBuilder'
REGEX_SERIAL="^Canopy_Test_(${STEMS})_MPI_SERIAL_np_[1-6]\$"
REGEX_HIP="^Canopy_Test_(${STEMS})_MPI_HIP_np_[1-4]\$"

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
# Cray static-TLS workaround (systems/tuolumne/claude.md).
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000

JOBID=$(flux job id --to=f58 "$(flux getattr jobid 2>/dev/null)" 2>/dev/null || echo unknown)

echo "=== provenance ==="
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
spack env status
CC --version | head -n 3
echo "git HEAD: $(git -C ${CANOPY_SRC} rev-parse HEAD)"
git -C ${CANOPY_SRC} status --porcelain -- src examples tests
for s in CartesianTaylorSolve CommunicationPlan DownwardSweep MultiSolve TreeBuilder; do
    for b in SERIAL HIP; do
        f=$(find ${CANOPY_BUILD}/tests -maxdepth 2 -name "Canopy_Test_${s}_MPI_${b}" -type f | head -n 1)
        echo "binary: ${f} $(stat -c '%y' ${f}) md5 $(md5sum ${f} | cut -d' ' -f1)"
    done
done
echo "command 1: ctest --output-on-failure -R '${REGEX_SERIAL}'"
echo "command 2: ctest --output-on-failure -R '${REGEX_HIP}' (HIP environment)"
echo "=================="

cd ${CANOPY_BUILD}

echo "=== SERIAL ==="
ctest --output-on-failure -R "${REGEX_SERIAL}"
rc_serial=$?
cp Testing/Temporary/LastTest.log ${CANOPY_BUILD}/ctest-cheap-sweep-serial.${JOBID}.LastTest.log
echo "ctest SERIAL rc=${rc_serial}"

echo "=== HIP ==="
export MPICH_GPU_SUPPORT_ENABLED=1
export GTL_HSA_VSMSG_CUTOFF_SIZE=4096
export FI_CXI_ATS=0
export HSA_XNACK=1
export MPICH_SMP_SINGLE_COPY_MODE=NONE
export OMP_NUM_THREADS=8
ctest --output-on-failure -R "${REGEX_HIP}"
rc_hip=$?
cp Testing/Temporary/LastTest.log ${CANOPY_BUILD}/ctest-cheap-sweep-hip.${JOBID}.LastTest.log
echo "ctest HIP rc=${rc_hip}"

if [ ${rc_serial} -ne 0 ] || [ ${rc_hip} -ne 0 ]; then
    exit 1
fi
exit 0
