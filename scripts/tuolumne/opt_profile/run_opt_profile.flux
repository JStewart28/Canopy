#!/bin/bash
# flux: --job-name=canopy-opt-profile
# flux: --nodes=4
# flux: --exclusive
# flux: --time-limit=60m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/p/lustre5/stewartj/Canopy/opt_logs/{{name}}.{{jobid}}.log
#
# The optimization profiling suite: the fixed set of runs that every
# optimization design under tasks/ is measured with, and that the baseline in
# /p/lustre5/stewartj/Canopy/opt_baseline/ was produced by. See
# scripts/tuolumne/opt_profile/README.md.
#
#   flux batch scripts/tuolumne/opt_profile/run_opt_profile.flux \
#       <stage_dir> <out_dir> ["<extra scaling args>"] ["<extra replay args>"]
#
# <stage_dir> comes from stage_opt_profile.sh (bin/ + COMMIT). One log per
# launch goes to <out_dir>/<config>.log. Extra args are appended to every
# launch of that driver; leave them empty for a run comparable to the baseline.

STAGE=$1
OUT=$2
EXTRA_SCALING=${3:-}
EXTRA_REPLAY=${4:-}
if [ -z "${STAGE}" ] || [ -z "${OUT}" ] || [ ! -f "${STAGE}/COMMIT" ]; then
    echo "usage: run_opt_profile.flux <stage_dir> <out_dir> [scaling args] [replay args]" >&2
    exit 2
fi

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

DATA=/p/lustre5/stewartj/canopy/replay/deforming_sheet_483k/dense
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
echo "extra scaling args: '${EXTRA_SCALING}'"
echo "extra replay args: '${EXTRA_REPLAY}'"
echo "=================="
} | tee ${OUT}/provenance.${JOBID}.txt

cd ${OUT}
status=0
# launch <config> <np> <done marker regex> <exe> <args...>
# Multi-node runs segfault at exit after finishing (README Known Issues), so a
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

S='^### CANOPY_SCALING done'
R='^REPLAY_DONE'
B=${STAGE}/bin
for basis in lap ct; do
    exe=${B}/scaling_breakdown
    [ ${basis} = ct ] && exe=${B}/scaling_breakdown_ct
    launch ${basis}_np01 1  "${S}" ${exe} -N 500000  -l shared ${EXTRA_SCALING}
    launch ${basis}_np04 4  "${S}" ${exe} -N 500000  -l strong ${EXTRA_SCALING}
    launch ${basis}_np16 16 "${S}" ${exe} -N 500000  -l strong ${EXTRA_SCALING}
    launch ${basis}_w16  16 "${S}" ${exe} -N 8000000 -l weak   ${EXTRA_SCALING}
done
ADM="--maintain-policy admissible --complete-octants 1 --empty-leaf-pairs near-occupied"
for np in 1 4; do
    n=$(printf '%02d' ${np})
    launch rep_exact_np${n} ${np} "${R}" ${B}/maintain_replay --label exact_np${n} ${EXTRA_REPLAY} ${DATA}
    launch rep_adm_np${n}   ${np} "${R}" ${B}/maintain_replay --label adm_np${n} ${ADM} ${EXTRA_REPLAY} ${DATA}
done
echo "### suite status=${status}"
exit ${status}
