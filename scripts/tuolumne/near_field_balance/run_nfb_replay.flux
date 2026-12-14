#!/bin/bash
# flux: --job-name=canopy-nfb-replay
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=15m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/p/lustre5/stewartj/Canopy/opt_near-field-balance/logs/{{name}}.{{jobid}}.log
############################################################################
# Copyright (c) 2025 by the Canopy authors                                 #
# All rights reserved.                                                     #
#                                                                          #
# This file is part of the Canopy library. Canopy is distributed under a   #
# BSD 3-clause license. For the licensing terms see the LICENSE file in    #
# the top-level directory.                                                 #
#                                                                          #
# SPDX-License-Identifier: BSD-3-Clause                                    #
############################################################################
# Replay of the recorded deforming-sheet trajectory (dense/) under each
# partition weight (tasks/near-field-balance.md, "Validation at scale").
#
#   flux batch run_nfb_replay.flux <stage> <run_dir> <np> <policies> <weights> <reps>
#
# <stage>     directory written by stage_nfb.sh (bin/maintain_replay, COMMIT,
#             DIRTY, build_config.txt, MD5)
# <run_dir>   one <tag>.log per launch is written here
# <np>        ranks, one APU each, 4 per node; launched on max(1, np/4) nodes,
#             so submit a copy whose --nodes directive matches
# <policies>  comma list of ex (exact) and adm (admissible, complete octants,
#             near-occupied empty-leaf pairs)
# <weights>   comma list of --partition-weight values (count,near-field)
# <reps>      comma list of rep names (a,b)
#
# One launch per rep, policy and weight, in that nesting. Tag
# <policy>_<w>_np<NN>_<rep>, where <w> is `near` for near-field and the value
# itself otherwise. After each launch: `### launch <tag> rc=<rc> done=<0|1>`
# (done = the log has REPLAY_DONE). Last line `### nfb status=<0|1>`, 0 when
# every launch has done=1; the job exits with that status.

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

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

if [ $# -ne 6 ]; then
    echo "usage: $0 <stage> <run_dir> <np> <policies> <weights> <reps>" >&2
    exit 2
fi
STAGE=$1
RUN_DIR=$2
NP=$3
IFS=, read -r -a POLICIES <<< "$4"
IFS=, read -r -a WEIGHTS <<< "$5"
IFS=, read -r -a REPS <<< "$6"
EXE=${STAGE}/bin/maintain_replay
DATA=/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense

[[ "${NP}" =~ ^[1-9][0-9]*$ ]] || { echo "bad <np>: ${NP}" >&2; exit 2; }
NODES=$(( NP / 4 ))
[ ${NODES} -lt 1 ] && NODES=1
for p in "${POLICIES[@]}"; do
    case "${p}" in ex|adm) ;; *) echo "bad policy: ${p}" >&2; exit 2 ;; esac
done

echo "=== provenance ==="
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
echo "args: $*"
spack env status
CC --version | head -n 3
echo "stage: ${STAGE}"
echo "COMMIT: $(cat ${STAGE}/COMMIT)"
echo "DIRTY:"; cat ${STAGE}/DIRTY
echo "build_config.txt:"; cat ${STAGE}/build_config.txt
md5=$(md5sum ${EXE} | cut -d' ' -f1)
echo "binary: ${EXE} md5 ${md5} stage MD5 $(cat ${STAGE}/MD5)"
echo "np: ${NP} nodes: ${NODES}"
echo "=================="
if [ "${md5}" != "$(cat ${STAGE}/MD5)" ]; then
    echo "### nfb md5 mismatch: ${EXE}"
    echo "### nfb status=1"
    exit 1
fi

mkdir -p ${RUN_DIR}
status=0
for rep in "${REPS[@]}"; do
    for pol in "${POLICIES[@]}"; do
        case "${pol}" in
            ex)  PARGS="--maintain-policy exact" ;;
            adm) PARGS="--maintain-policy admissible --complete-octants 1 --empty-leaf-pairs near-occupied" ;;
        esac
        for w in "${WEIGHTS[@]}"; do
            wtag=${w}
            [ "${w}" = near-field ] && wtag=near
            tag=$(printf '%s_%s_np%02d_%s' "${pol}" "${wtag}" "${NP}" "${rep}")
            log=${RUN_DIR}/${tag}.log
            cmd="flux run --ntasks=${NP} --nodes=${NODES} --exclusive --gpus-per-task=1 --cores-per-task=8 --setopt=mpibind=verbose:1 ${EXE} ${PARGS} --partition-weight ${w} --label ${tag} ${DATA}"
            echo "### command ${tag}: ${cmd}"
            ${cmd} > ${log} 2>&1
            rc=$?
            done_=0
            grep -q '^REPLAY_DONE ' ${log} && done_=1
            [ ${done_} -eq 1 ] || status=1
            echo "### launch ${tag} rc=${rc} done=${done_}"
        done
    done
done
echo "### nfb status=${status}"
exit ${status}
