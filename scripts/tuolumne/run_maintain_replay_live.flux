#!/bin/bash
# flux: --job-name=canopy-maintain-replay-live
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=15m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy/build-tuolumne/maintain_replay/{{name}}.{{jobid}}.log
#
# T5b of tasks/cheap-maintain.md: the recorded deforming-sheet trajectory
# (dense/) through auto_maintain + solve with and without live cells, one log
# per launch in build-tuolumne/maintain_replay/:
#   1. np 1, --complete-octants 0
#   2. np 1, --complete-octants 1 --empty-leaf-pairs all
#   3. np 1, --complete-octants 1 --empty-leaf-pairs near-occupied
#   4. np 4, --complete-octants 1 --empty-leaf-pairs near-occupied
#   5. np 4, --complete-octants 1 --empty-leaf-pairs near-occupied
#            --maintain-policy admissible
# Arguments select launches by number (e.g. "1 2"); none runs all five.
#
# Submit from the canopy checkout:
#   flux batch scripts/tuolumne/run_maintain_replay_live.flux [launch numbers]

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

LAUNCHES=("$@")
[ ${#LAUNCHES[@]} -eq 0 ] && LAUNCHES=(1 2 3 4 5)

echo "=== provenance ==="
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
echo "launches: ${LAUNCHES[*]}"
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
status=0
launch() {
    local n=$1 np=$2
    shift 2
    local log=${OUTDIR}/replay_live_L${n}_np$(printf '%02d' ${np}).${JOBID}.log
    local cmd="flux run --ntasks=${np} --nodes=1 --exclusive --gpus-per-task=1 --cores-per-task=8 --setopt=mpibind=verbose:1 ${EXE} --label live_L${n} $* ${DATA}/dense"
    echo "### launch ${n} np=${np} log=${log}"
    echo "### command: ${cmd}"
    flux run --ntasks=${np} --nodes=1 --exclusive \
        --gpus-per-task=1 --cores-per-task=8 \
        --setopt=mpibind=verbose:1 \
        ${EXE} --label live_L${n} "$@" ${DATA}/dense 2>&1 | tee ${log} | \
        grep --line-buffered -E '^REPLAY(_CONFIG|_SETUP|_DONE)? |WARNING|[Ee]rror|abort|Abort'
    # grep exits 1 when it matched nothing; the driver's status is what counts.
    local rc=${PIPESTATUS[0]}
    echo "### launch ${n} np=${np} rc=${rc}"
    [ ${rc} -ne 0 ] && status=${rc}
}

for n in "${LAUNCHES[@]}"; do
    case ${n} in
    1) launch 1 1 --complete-octants 0 ;;
    2) launch 2 1 --complete-octants 1 --empty-leaf-pairs all ;;
    3) launch 3 1 --complete-octants 1 --empty-leaf-pairs near-occupied ;;
    4) launch 4 4 --complete-octants 1 --empty-leaf-pairs near-occupied ;;
    5) launch 5 4 --complete-octants 1 --empty-leaf-pairs near-occupied \
           --maintain-policy admissible ;;
    *) echo "### unknown launch ${n}"; status=2 ;;
    esac
done
echo "### job status=${status}"
exit ${status}
