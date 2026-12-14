#!/bin/bash
# flux: --job-name=canopy-ctest-nfb
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=30m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-near-field-balance/build-tuolumne/{{name}}.{{jobid}}.log
#
# The Gate of tasks/near-field-balance.md:
#   flux batch scripts/tuolumne/run_ctest_near_field_balance.flux <tag> '<StemA|StemB>' <serial|both>
# Runs the named stems at SERIAL np 1-6, then, with `both`, under the HIP
# environment of systems/tuolumne/claude.md section 4, at HIP np 1-4. Each
# LastTest.log is copied to
# build-tuolumne/ctest-nfb-<tag>-{serial,hip}.<jobid>.LastTest.log.
# The rank-to-GPU binding is the ctest registration's (run_cmake_tuolumne.sh).

if [ $# -ne 3 ] || { [ "$3" != "serial" ] && [ "$3" != "both" ]; }; then
    echo "usage: flux batch $0 <tag> '<StemA|StemB>' <serial|both>" >&2
    exit 2
fi
TAG=$1
STEMS=$2
MODE=$3

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-near-field-balance
CANOPY_BUILD=${CANOPY_SRC}/build-tuolumne
# A batch script's environment may lack FLUX_JOB_ID; the instance's jobid
# attribute names the same job.
JOBID=${FLUX_JOB_ID:-$(flux getattr jobid 2>/dev/null)}
if [ -n "${JOBID}" ]; then
    JOBID=$(FLUX_F58_FORCE_ASCII=1 flux job id --to=f58 "${JOBID}" 2>/dev/null || echo "${JOBID}")
else
    JOBID=nojob
fi

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=8
# Cray static-TLS workaround (systems/tuolumne/claude.md).
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000

REGEX_SERIAL="^Canopy_Test_(${STEMS})_MPI_SERIAL_np_[1-6]\$"
REGEX_HIP="^Canopy_Test_(${STEMS})_MPI_HIP_np_[1-4]\$"

echo "=== provenance ==="
echo "tag: ${TAG}"
echo "mode: ${MODE}"
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
spack env status
CC --version | head -n 3
echo "git HEAD: $(git -C ${CANOPY_SRC} rev-parse HEAD)"
echo "git status --porcelain -- src tests:"
git -C ${CANOPY_SRC} status --porcelain -- src tests
for stem in ${STEMS//|/ }; do
    for dev in SERIAL HIP; do
        b=Canopy_Test_${stem}_MPI_${dev}
        f=$(find ${CANOPY_BUILD}/tests -maxdepth 2 -name "$b" -type f | head -n 1)
        if [ -z "$f" ]; then
            echo "binary: $b MISSING"
        else
            echo "binary: ${f} $(stat -c '%y' ${f}) md5 $(md5sum ${f} | cut -d' ' -f1)"
        fi
    done
done
echo "command: ctest --output-on-failure -R '${REGEX_SERIAL}'"
if [ "${MODE}" = "both" ]; then
    echo "command: ctest --output-on-failure -R '${REGEX_HIP}'"
fi
echo "=================="

cd ${CANOPY_BUILD}
ctest --output-on-failure -R "${REGEX_SERIAL}"
rc_serial=$?
cp Testing/Temporary/LastTest.log \
    ${CANOPY_BUILD}/ctest-nfb-${TAG}-serial.${JOBID}.LastTest.log

if [ "${MODE}" = "both" ]; then
    # HIP environment (systems/tuolumne/claude.md section 4).
    export MPICH_GPU_SUPPORT_ENABLED=1
    export GTL_HSA_VSMSG_CUTOFF_SIZE=4096
    export FI_CXI_ATS=0
    export HSA_XNACK=1
    export MPICH_SMP_SINGLE_COPY_MODE=NONE

    ctest --output-on-failure -R "${REGEX_HIP}"
    rc_hip=$?
    cp Testing/Temporary/LastTest.log \
        ${CANOPY_BUILD}/ctest-nfb-${TAG}-hip.${JOBID}.LastTest.log
else
    rc_hip=skipped
fi

echo "rc_serial=${rc_serial} rc_hip=${rc_hip}"
if [ ${rc_serial} -ne 0 ]; then
    exit 1
fi
if [ "${rc_hip}" != "skipped" ] && [ ${rc_hip} -ne 0 ]; then
    exit 1
fi
exit 0
