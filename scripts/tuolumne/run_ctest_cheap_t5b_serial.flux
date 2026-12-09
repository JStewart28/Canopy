#!/bin/bash
# flux: --job-name=canopy-ctest-cheap-t5b-serial
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=20m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy/build-tuolumne/{{name}}.{{jobid}}.log
#
# T5b of tasks/cheap-maintain.md, SERIAL half of the exit criterion:
# CommunicationPlan, MultiSolve and DownwardSweep at np 1-6. Submit from the
# canopy checkout.

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy
CANOPY_BUILD=${CANOPY_SRC}/build-tuolumne

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
# Cray static-TLS workaround (systems/tuolumne/claude.md).
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000

REGEX='^Canopy_Test_(CommunicationPlan|MultiSolve|DownwardSweep)_MPI_SERIAL_np_[1-6]$'
JOBID=$(flux job id --to=f58 "$(flux getattr jobid 2>/dev/null)" 2>/dev/null || echo unknown)

echo "=== provenance ==="
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
spack env status
CC --version | head -n 3
echo "git HEAD: $(git -C ${CANOPY_SRC} rev-parse HEAD)"
git -C ${CANOPY_SRC} status --porcelain -- src examples tests
for b in Canopy_Test_CommunicationPlan_MPI_SERIAL Canopy_Test_MultiSolve_MPI_SERIAL \
         Canopy_Test_DownwardSweep_MPI_SERIAL; do
    f=$(find ${CANOPY_BUILD}/tests -maxdepth 2 -name "$b" -type f | head -n 1)
    echo "binary: ${f} $(stat -c '%y' ${f}) md5 $(md5sum ${f} | cut -d' ' -f1)"
done
echo "command: ctest --output-on-failure -R '${REGEX}'"
echo "=================="

cd ${CANOPY_BUILD}
ctest --output-on-failure -R "${REGEX}"
rc=$?
cp Testing/Temporary/LastTest.log ${CANOPY_BUILD}/ctest-cheap-t5b-serial.${JOBID}.LastTest.log
echo "ctest rc=${rc}"
exit ${rc}
