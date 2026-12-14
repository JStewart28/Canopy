#!/bin/bash
# flux: --job-name=canopy-swt-v1
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=20m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/p/lustre5/stewartj/Canopy/opt_logs/{{name}}.{{jobid}}.log
#
# Copyright (c) 2025 by the Canopy authors. All rights reserved.
# This file is part of the Canopy library. Canopy is distributed under a
# BSD 3-clause license. For the licensing terms see the LICENSE file in the
# top-level directory.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# V1 of tasks/solve-work-trim.md: one staged maintain_replay run on the 483k
# replay with --solve-outputs both and then gradient, at np 1 and np 4.
#
#   solve_work_trim_v1.flux <stage_dir> <out_dir> [<suffix>]
#
# both runs log to <out_dir>/runs_both<suffix>/<config>.log, gradient runs to
# <out_dir>/runs_grad<suffix>/<config>.log, so
#   opt_profile.py compare runs_both<suffix> runs_grad<suffix>
# pairs them with both as the baseline. Each both launch writes the gradient
# at the last level to <out_dir>/grad_np<n><suffix>.f64, and the
# gradient launch at the same rank count compares against it (REPLAY_FIELD).
# The environment and the launch helper are run_opt_profile.flux's.

STAGE=$1
BASE=$2
SUFFIX=${3:-}
if [ -z "${STAGE}" ] || [ -z "${BASE}" ] || [ ! -f "${STAGE}/COMMIT" ]; then
    echo "usage: solve_work_trim_v1.flux <stage_dir> <out_dir> [<suffix>]" >&2
    exit 2
fi

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

DATA=/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense
L=2013
RB=${BASE}/runs_both${SUFFIX}
RG=${BASE}/runs_grad${SUFFIX}
mkdir -p ${RB} ${RG}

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
{
echo "=== provenance ==="
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
echo "commit: $(cat ${STAGE}/COMMIT)"
echo "uncommitted:"; cat ${STAGE}/DIRTY 2>/dev/null
cat ${STAGE}/build_config.txt 2>/dev/null
for b in ${STAGE}/bin/*; do echo "binary: ${b} md5 $(md5sum ${b} | cut -d' ' -f1)"; done
spack env status
echo "replay data: ${DATA} last level ${L}"
echo "runs: ${RB} ${RG}"
echo "=================="
} | tee ${BASE}/provenance${SUFFIX}.${JOBID}.txt

status=0
# launch <config> <np> <done marker regex> <exe> <args...>
# Multi-node runs segfault at exit after finishing (Known_issues.md), so a
# launch is judged by its done marker, not by its exit code.
launch() {
    local cfg=$1 np=$2 marker=$3
    shift 3
    local nodes=$(( (np + 3) / 4 ))
    local log=${OUT}/${cfg}.log
    echo "### ${cfg} np=${np} nodes=${nodes}: $*"
    local t0=$(date +%s)
    flux run --ntasks=${np} --nodes=${nodes} --exclusive \
        --gpus-per-task=1 --cores-per-task=8 \
        --setopt=mpibind=verbose:1 "$@" > ${log} 2>&1
    local rc=$?
    if grep -qE "${marker}" ${log}; then
        echo "### ${cfg} done rc=${rc} $(( $(date +%s) - t0 ))s"
    else
        echo "### ${cfg} FAILED rc=${rc} (no done marker) log=${log}"
        status=1
    fi
}

R='^REPLAY_DONE'
B=${STAGE}/bin
for np in 1 4; do
    n=$(printf '%02d' ${np})
    G=${BASE}/grad_np${n}${SUFFIX}.f64
    OUT=${RB}
    launch rep_exact_np${n} ${np} "${R}" ${B}/maintain_replay --label exact_np${n} \
        --solve-outputs both --gradient-out-level ${L} --gradient-out ${G} ${DATA}
    OUT=${RG}
    launch rep_exact_np${n} ${np} "${R}" ${B}/maintain_replay --label exact_np${n} \
        --solve-outputs gradient --gradient-out-level ${L} --gradient-ref ${G} ${DATA}
    grep -h '^REPLAY_FIELD' ${RG}/rep_exact_np${n}.log | sed "s/^/### np${n} /"
done
echo "### suite status=${status}"
exit ${status}
