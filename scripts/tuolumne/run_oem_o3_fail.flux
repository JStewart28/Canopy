#!/bin/bash
# flux: --job-name=canopy-oem-o3-fail
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=10m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-exact-maintain/build-tuolumne/{{name}}.{{jobid}}.log
#
# SPDX-License-Identifier: BSD-3-Clause
#
# tasks/opt-exact-maintain.md O3 step 4 (failure direction): run the whole
# MultiSolve SERIAL binary at np 3 against a deliberately changed build
# (neighbour edge weight 2 instead of 1 in TreePartitioner::partition_cells).
# Its [Canopy diag] partition ... hash= lines are expected to differ from O0's.

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-exact-maintain
CANOPY_BUILD=${CANOPY_SRC}/build-tuolumne
BIN=${CANOPY_BUILD}/tests/Canopy_Test_MultiSolve_MPI_SERIAL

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

cd ${CANOPY_BUILD}/tests
flux run --ntasks=3 --nodes=1 --exclusive --cores-per-task=1 ${BIN} 2>&1
rc=$?
echo "np=3 rc=${rc}"
exit ${rc}
