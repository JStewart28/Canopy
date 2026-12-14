#!/bin/bash
# flux: --job-name=canopy-mo2-t2-failure
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=10m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-maintain-opt2/build-tuolumne/{{name}}.{{jobid}}.log
#
# T2 step 5 of tasks/maintain-opt2.md, the failure direction: with a temporary,
# uncommitted edit that makes m2l_interaction_lists() return the empty member
# instead of throwing, CommunicationPlan.emissionsOnlyKeepsTransfers must fail
# at its EXPECT_THROW and nowhere else. Runs that one test at SERIAL np 2 with
# the SERIAL binding of systems/tuolumne/claude.md section 4.

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-maintain-opt2
CANOPY_BUILD=${CANOPY_SRC}/build-tuolumne
JOBID=${FLUX_JOB_ID:-nojob}

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=8
# Cray static-TLS workaround (systems/tuolumne/claude.md).
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000

BIN=$(find ${CANOPY_BUILD}/tests -maxdepth 2 -name Canopy_Test_CommunicationPlan_MPI_SERIAL -type f | head -n 1)

echo "=== provenance ==="
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
spack env status
CC --version | head -n 3
echo "git HEAD: $(git -C ${CANOPY_SRC} rev-parse HEAD)"
echo "git status --porcelain -- src tests examples:"
git -C ${CANOPY_SRC} status --porcelain -- src tests examples
git -C ${CANOPY_SRC} diff -- src
if [ -z "${BIN}" ]; then
    echo "binary: Canopy_Test_CommunicationPlan_MPI_SERIAL MISSING"
    exit 2
fi
echo "binary: ${BIN} $(stat -c '%y' ${BIN}) md5 $(md5sum ${BIN} | cut -d' ' -f1)"
echo "=================="

flux run --ntasks=2 --nodes=1 --exclusive --cores-per-task=1 ${BIN} \
    --gtest_filter='CommunicationPlan.emissionsOnlyKeepsTransfers'
rc=$?
echo "rc=${rc}"
exit ${rc}
