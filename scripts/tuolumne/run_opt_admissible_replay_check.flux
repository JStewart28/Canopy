#!/bin/bash
# flux: --job-name=canopy-opt-admissible-replay-check
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=20m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/p/lustre5/stewartj/Canopy/opt_admissible-maintain/logs/{{name}}.{{jobid}}.log
#
# SPDX-License-Identifier: BSD-3-Clause
#
# T5 of tasks/opt-admissible-maintain.md: the level-2013 gradient of the
# recorded deforming-sheet trajectory, baseline binary against the branch
# binary staged in <check_dir>/bin/, at np 1 and np 4:
#   a. baseline, admissible, writes ref_adm_npNN.f64
#   b. baseline, admissible, compares with ref_adm   (HIP noise floor)
#   c. baseline, defaults,   writes ref_exact_npNN.f64
#   d. branch,   admissible, compares with ref_adm
#   e. branch,   defaults,   compares with ref_exact
#   f. branch,   admissible, compares with ref_exact (failure direction)
# One log per launch: <check_dir>/<letter>_npNN.log. A launch is judged by its
# REPLAY_DONE line; the tolerances are applied by reading the logs.
#
#   flux batch scripts/tuolumne/run_opt_admissible_replay_check.flux <check_dir>
#
# <check_dir> holds bin/maintain_replay and COMMIT.

CHECK=$1
if [ -z "${CHECK}" ] || [ ! -f "${CHECK}/COMMIT" ]; then
    echo "usage: run_opt_admissible_replay_check.flux <check_dir>  (needs <check_dir>/COMMIT and bin/maintain_replay)" >&2
    exit 2
fi

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

BRANCH=${CHECK}/bin/maintain_replay
BASE=/p/lustre5/stewartj/Canopy/opt_baseline/stage/bin/maintain_replay
DATA=/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense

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
echo "commit: $(cat ${CHECK}/COMMIT)"
echo "branch binary: ${BRANCH} md5 $(md5sum ${BRANCH} | cut -d' ' -f1)"
echo "baseline binary: ${BASE} md5 $(md5sum ${BASE} | cut -d' ' -f1)"
echo "=================="

ADMISSIBLE="--maintain-policy admissible --complete-octants 1 --empty-leaf-pairs near-occupied"

cd ${CHECK}
status=0
# launch <letter> <np> <exe> <driver args...>
launch() {
    local l=$1 np=$2 exe=$3
    shift 3
    local n=$(printf '%02d' ${np})
    local log=${CHECK}/${l}_np${n}.log
    echo "### launch ${l} np=${np} log=${log}"
    echo "### command: ${exe} --label ${l}_np${n} $* ${DATA}"
    local t0=$(date +%s)
    flux run --ntasks=${np} --nodes=1 --exclusive \
        --gpus-per-task=1 --cores-per-task=8 \
        --setopt=mpibind=verbose:1 \
        ${exe} --label ${l}_np${n} "$@" ${DATA} 2>&1 | tee ${log} | \
        grep --line-buffered -E '^REPLAY(_DONE|_FIELD|_GRADIENT_OUT)? |WARNING|[Ee]rror|abort|Abort'
    local rc=${PIPESTATUS[0]}
    local dt=$(( $(date +%s) - t0 ))
    if grep -q '^REPLAY_DONE' ${log}; then
        echo "### launch ${l} np=${np} done rc=${rc} ${dt}s"
    else
        echo "### launch ${l} np=${np} FAILED rc=${rc} (no REPLAY_DONE) ${dt}s"
        status=1
    fi
}

for np in 1 4; do
    n=$(printf '%02d' ${np})
    G="--gradient-out-level 2013"
    launch a ${np} ${BASE}   ${ADMISSIBLE} ${G} --gradient-out ${CHECK}/ref_adm_np${n}.f64
    launch b ${np} ${BASE}   ${ADMISSIBLE} ${G} --gradient-ref ${CHECK}/ref_adm_np${n}.f64
    launch c ${np} ${BASE}                 ${G} --gradient-out ${CHECK}/ref_exact_np${n}.f64
    launch d ${np} ${BRANCH} ${ADMISSIBLE} ${G} --gradient-ref ${CHECK}/ref_adm_np${n}.f64
    launch e ${np} ${BRANCH}               ${G} --gradient-ref ${CHECK}/ref_exact_np${n}.f64
    launch f ${np} ${BRANCH} ${ADMISSIBLE} ${G} --gradient-ref ${CHECK}/ref_exact_np${n}.f64
done
echo "### job status=${status}"
exit ${status}
