#!/bin/bash
# flux: --job-name=canopy-ctest-sloc-hip
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=30m
# flux: --output={{name}}.{{jobid}}.log
# flux: -q pdebug
#
# Gate for plans/sloc-src-simplify.md and plans/sloc-tests-simplify.md:
# every test stem, HIP backend, ranks 1-4 (one APU per rank; see
# systems/tuolumne/claude.md).

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_BUILD=${CANOPY_BUILD:-/g/g20/stewartj/research-bridges/canopy-dev/Canopy/build-tuolumne}

export MPICH_GPU_SUPPORT_ENABLED=1
export GTL_HSA_VSMSG_CUTOFF_SIZE=4096
export FI_CXI_ATS=0
export HSA_XNACK=1
export MPICH_SMP_SINGLE_COPY_MODE=NONE
export OMP_NUM_THREADS=24
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000

cd ${CANOPY_BUILD}

# Every stem; SingleSolve runs last in its own ctest call, without np 4, because
# its np 4 failure can stall a later test in the same run (Known_issues.md).
STEMS=${STEMS:-CartesianTaylorSolve|CommunicationPlan|DownwardSweep|FarFieldContract|LaplaceSolve|MultiSolve|P2P|TreeBuilder|TreePartitioner|UpwardSweep}
NONMPI=${NONMPI:-CartesianTaylor|Helpers|LaplaceKernel}
SINGLESOLVE=${SINGLESOLVE:-1}
rc=0
ctest --output-on-failure \
  -R "^Canopy_Test_(${STEMS})_MPI_HIP_np_[1-4]\$|^Canopy_Test_(${NONMPI})_HIP\$" || rc=1
if [ "${SINGLESOLVE}" = 1 ]; then
  ctest --output-on-failure -R "^Canopy_Test_SingleSolve_MPI_HIP_np_[123]\$" || rc=1
fi
exit $rc
