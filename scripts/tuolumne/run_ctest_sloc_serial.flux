#!/bin/bash
# flux: --job-name=canopy-ctest-sloc-serial
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=45m
# flux: --output={{name}}.{{jobid}}.log
# flux: -q pdebug
#
# Gate for plans/sloc-src-simplify.md: the stems touched by the removal of the
# superseded comm-plan / classify / op-table paths, SERIAL backend, ranks 1-6.

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_BUILD=/g/g20/stewartj/research-bridges/canopy-dev/Canopy/build-tuolumne

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000

cd ${CANOPY_BUILD}

STEMS=${STEMS:-CommunicationPlan|P2P|DownwardSweep|LaplaceSolve|MultiSolve}
ctest --output-on-failure -R "^Canopy_Test_(${STEMS})_MPI_SERIAL_np_[1-6]\$"
exit $?
