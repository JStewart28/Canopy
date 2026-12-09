#!/bin/bash
# flux: --job-name=canopy-maintain-replay-t6-np16
# flux: --nodes=4
# flux: --exclusive
# flux: --time-limit=15m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy/build-tuolumne/maintain_replay/{{name}}.{{jobid}}.log
#
# T6 of tasks/cheap-maintain.md: the recorded deforming-sheet trajectory
# (dense/) at np 16 on 4 nodes, one APU per rank, under AdmissibleTopology
# with complete octants and near-occupied empty-leaf pairs. One log in
# build-tuolumne/maintain_replay/.
#
# Submit from the canopy checkout:
#   flux batch scripts/tuolumne/run_maintain_replay_t6_np16.flux

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy
CANOPY_BUILD=${CANOPY_SRC}/build-tuolumne
EXE=${CANOPY_BUILD}/examples/06_maintain_replay/maintain_replay
DATA=/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k
OUTDIR=${CANOPY_BUILD}/maintain_replay
mkdir -p ${OUTDIR}

export MPICH_GPU_SUPPORT_ENABLED=1
export GTL_HSA_VSMSG_CUTOFF_SIZE=4096
export FI_CXI_ATS=0
export HSA_XNACK=1
export MPICH_SMP_SINGLE_COPY_MODE=NONE
export OMP_NUM_THREADS=8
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
echo "build: ${CANOPY_BUILD}"
grep -E '^Canopy_ENABLE_PROFILING:|^Canopy_PROFILING_LEVEL:' ${CANOPY_BUILD}/CMakeCache.txt
echo "binary: ${EXE} $(stat -c '%y' ${EXE}) md5 $(md5sum ${EXE} | cut -d' ' -f1)"
echo "=================="

cd ${OUTDIR}
set -o pipefail
log=${OUTDIR}/replay_t6_L7_dense_np16.${JOBID}.log
ARGS="--label t6_L7 --maintain-policy admissible --complete-octants 1 --empty-leaf-pairs near-occupied"
echo "### launch 7 np=16 log=${log}"
echo "### command: flux run --ntasks=16 --nodes=4 --exclusive --gpus-per-task=1 --cores-per-task=8 --setopt=mpibind=verbose:1 ${EXE} ${ARGS} ${DATA}/dense"
flux run --ntasks=16 --nodes=4 --exclusive \
    --gpus-per-task=1 --cores-per-task=8 \
    --setopt=mpibind=verbose:1 \
    ${EXE} ${ARGS} ${DATA}/dense 2>&1 | tee ${log} | \
    grep --line-buffered -E '^REPLAY(_CONFIG|_SETUP|_DONE)? |WARNING|[Ee]rror|abort|Abort'
# grep exits 1 when it matched nothing; the driver's status is what counts.
rc=${PIPESTATUS[0]}
echo "### launch 7 np=16 rc=${rc}"
exit ${rc}
