#!/bin/bash
# flux: --job-name=canopy-ctest-mo2
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=30m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-maintain-opt2/build-tuolumne/{{name}}.{{jobid}}.log
#
# The Gate of tasks/maintain-opt2.md:
#   flux batch scripts/tuolumne/run_ctest_maintain_opt2.flux <tag> '<StemA|StemB>' <serial|both>
# Runs the named stems at SERIAL np 1-6. With `both` it then runs, with the HIP
# environment of systems/tuolumne/claude.md section 4, at HIP np 1-4 the stems
# whose _MPI_HIP binary exists. Each LastTest.log is copied to
# build-tuolumne/ctest-mo2-<tag>-{serial,hip}.<jobid>.LastTest.log.
# The rank-to-GPU binding is the ctest registration's (run_cmake_tuolumne.sh).

if [ $# -ne 3 ] || { [ "$3" != serial ] && [ "$3" != both ]; }; then
    echo "usage: flux batch $0 <tag> '<StemA|StemB>' <serial|both>" >&2
    exit 2
fi
TAG=$1
STEMS=$2
MODE=$3

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-maintain-opt2
CANOPY_BUILD=${CANOPY_SRC}/build-tuolumne
JOBID=${FLUX_JOB_ID:-nojob}

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=8
# Cray static-TLS workaround (systems/tuolumne/claude.md).
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000

find_binary() {
    find ${CANOPY_BUILD}/tests -maxdepth 2 -name "$1" -type f | head -n 1
}

HIP_STEMS=""
for stem in ${STEMS//|/ }; do
    if [ -n "$(find_binary Canopy_Test_${stem}_MPI_HIP)" ]; then
        HIP_STEMS="${HIP_STEMS:+${HIP_STEMS}|}${stem}"
    fi
done

REGEX_SERIAL="^Canopy_Test_(${STEMS})_MPI_SERIAL_np_[1-6]\$"
REGEX_HIP="^Canopy_Test_(${HIP_STEMS})_MPI_HIP_np_[1-4]\$"

echo "=== provenance ==="
echo "tag: ${TAG}"
echo "mode: ${MODE}"
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
spack env status
CC --version | head -n 3
echo "git HEAD: $(git -C ${CANOPY_SRC} rev-parse HEAD)"
echo "git status --porcelain -- src tests examples:"
git -C ${CANOPY_SRC} status --porcelain -- src tests examples
for stem in ${STEMS//|/ }; do
    for dev in SERIAL HIP; do
        b=Canopy_Test_${stem}_MPI_${dev}
        f=$(find_binary "$b")
        if [ -z "$f" ]; then
            echo "binary: $b MISSING"
        else
            echo "binary: ${f} $(stat -c '%y' ${f}) md5 $(md5sum ${f} | cut -d' ' -f1)"
        fi
    done
done
echo "command: ctest --output-on-failure -R '${REGEX_SERIAL}'"
if [ "${MODE}" = both ] && [ -n "${HIP_STEMS}" ]; then
    echo "command: ctest --output-on-failure -R '${REGEX_HIP}'"
else
    echo "command: HIP skipped (mode=${MODE}, HIP stems='${HIP_STEMS}')"
fi
echo "=================="

cd ${CANOPY_BUILD}
ctest --output-on-failure -R "${REGEX_SERIAL}"
rc_serial=$?
cp Testing/Temporary/LastTest.log \
    ${CANOPY_BUILD}/ctest-mo2-${TAG}-serial.${JOBID}.LastTest.log

rc_hip=0
if [ "${MODE}" = both ] && [ -n "${HIP_STEMS}" ]; then
    # HIP environment (systems/tuolumne/claude.md section 4).
    export MPICH_GPU_SUPPORT_ENABLED=1
    export GTL_HSA_VSMSG_CUTOFF_SIZE=4096
    export FI_CXI_ATS=0
    export HSA_XNACK=1
    export MPICH_SMP_SINGLE_COPY_MODE=NONE

    ctest --output-on-failure -R "${REGEX_HIP}"
    rc_hip=$?
    cp Testing/Temporary/LastTest.log \
        ${CANOPY_BUILD}/ctest-mo2-${TAG}-hip.${JOBID}.LastTest.log
fi

echo "rc_serial=${rc_serial} rc_hip=${rc_hip}"
if [ ${rc_serial} -ne 0 ] || [ ${rc_hip} -ne 0 ]; then
    exit 1
fi
exit 0
