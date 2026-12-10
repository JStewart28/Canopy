#!/bin/bash
# flux: --job-name=canopy-oem-o2-fail
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=10m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-exact-maintain/build-tuolumne/{{name}}.{{jobid}}.log
#
# SPDX-License-Identifier: BSD-3-Clause
#
# tasks/opt-exact-maintain.md O2 step 7 (failure direction): run
# testIndexedMatchesLegacyBasic from the SERIAL binary at np 2 against a
# deliberately broken build (M2L lists filled in descending order). The test
# is expected to fail.

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-exact-maintain
CANOPY_BUILD=${CANOPY_SRC}/build-tuolumne
BIN=${CANOPY_BUILD}/tests/Canopy_Test_CommunicationPlan_MPI_SERIAL

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000

JOBID=$(flux job id --to=f58 "$(flux getattr jobid 2>/dev/null)" 2>/dev/null || echo unknown)

echo "=== provenance ==="
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
spack env status
CC --version | head -n 3
echo "git HEAD: $(git -C ${CANOPY_SRC} rev-parse HEAD)"
git -C ${CANOPY_SRC} status --porcelain -- src examples tests
git -C ${CANOPY_SRC} diff -- src
echo "binary: ${BIN} $(stat -c '%y' ${BIN}) md5 $(md5sum ${BIN} | cut -d' ' -f1)"
echo "=================="

cd ${CANOPY_BUILD}
flux run --ntasks=2 --nodes=1 --exclusive --cores-per-task=1 ${BIN} \
    --gtest_filter='*IndexedMatchesLegacyBasic*' 2>&1
rc=$?
echo "np=2 rc=${rc}"
exit ${rc}
