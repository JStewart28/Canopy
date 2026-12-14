#!/bin/bash
# flux: --job-name=mncs-t1-smoke
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=15m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling/logs/{{name}}.{{jobid}}.log
#
# T1 smoke (tasks/multinode-comm-scaling.md): np 4 from $D/stage_T1, each
# driver with and without the comm-wait split. Checks that the *_wait keys
# appear only with the flag, that -S records resetup/recold, and that the
# barriers do not deadlock.
#
#   flux batch scripts/tuolumne/mncs_t1_smoke.flux

D=/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling
STAGE=${D}/stage_T1
OUT=${D}/smoke_T1
DATA=/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense
if [ ! -f "${STAGE}/COMMIT" ]; then
    echo "no stage at ${STAGE}" >&2
    exit 2
fi

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

mkdir -p ${OUT}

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
echo "=================="
} | tee ${OUT}/provenance.${JOBID}.txt

cd ${OUT}
status=0
# launch <config> <done marker regex> <exe> <args...>; judged by the marker
# (Known_issues.md: rc 139 at exit).
launch() {
    local cfg=$1 marker=$2
    shift 2
    local log=${OUT}/${cfg}.log
    echo "### ${cfg} np=4 nodes=1: $*"
    local t0=$(date +%s)
    flux run --ntasks=4 --nodes=1 --exclusive \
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

S='^### CANOPY_SCALING done'
R='^REPLAY_DONE'
B=${STAGE}/bin
CT="-N 500000 -l strong -q -S -r 1 -w 1 -s 1"
launch ct_np04_wt "${S}" ${B}/scaling_breakdown_ct ${CT} -W
launch ct_np04    "${S}" ${B}/scaling_breakdown_ct ${CT}
launch rep_exact_np04_wt "${R}" ${B}/maintain_replay --label exact_np04 --comm-wait-split ${DATA}
launch rep_exact_np04    "${R}" ${B}/maintain_replay --label exact_np04 ${DATA}

for f in ${OUT}/*.log; do
    echo "--- $(basename ${f}): wait keys $(grep -oE 'key=[a-z0-9_]+_wait' ${f} | sort -u | tr '\n' ' ')"
done
echo "### smoke status=${status}"
exit ${status}
