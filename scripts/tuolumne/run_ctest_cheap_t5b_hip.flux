#!/bin/bash
# flux: --job-name=canopy-ctest-cheap-t5b-hip
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=20m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy/build-tuolumne/{{name}}.{{jobid}}.log
#
# T5b of tasks/cheap-maintain.md, HIP half of the exit criterion:
# CommunicationPlan, MultiSolve and DownwardSweep at np 1-4. The rank-to-GPU
# binding is the ctest registration's (run_cmake_tuolumne.sh). Submit from
# the canopy checkout.

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy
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

REGEX='^Canopy_Test_(CommunicationPlan|MultiSolve|DownwardSweep)_MPI_HIP_np_[1-4]$'
JOBID=$(flux job id --to=f58 "$(flux getattr jobid 2>/dev/null)" 2>/dev/null || echo unknown)

echo "=== provenance ==="
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
spack env status
CC --version | head -n 3
echo "git HEAD: $(git -C ${CANOPY_SRC} rev-parse HEAD)"
git -C ${CANOPY_SRC} status --porcelain -- src examples tests
for b in Canopy_Test_CommunicationPlan_MPI_HIP Canopy_Test_MultiSolve_MPI_HIP \
         Canopy_Test_DownwardSweep_MPI_HIP; do
    f=$(find ${CANOPY_BUILD}/tests -maxdepth 2 -name "$b" -type f | head -n 1)
    echo "binary: ${f} $(stat -c '%y' ${f}) md5 $(md5sum ${f} | cut -d' ' -f1)"
done
echo "command: ctest --output-on-failure -R '${REGEX}'"
echo "=================="

cd ${CANOPY_BUILD}
ctest --output-on-failure -R "${REGEX}"
rc=$?
cp Testing/Temporary/LastTest.log ${CANOPY_BUILD}/ctest-cheap-t5b-hip.${JOBID}.LastTest.log
echo "ctest rc=${rc}"
exit ${rc}
