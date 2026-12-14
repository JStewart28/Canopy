#!/bin/bash
# flux: --job-name=canopy-ctest-mncs
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=20m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/p/lustre5/stewartj/Canopy/opt_multinode_comm_scaling/logs/{{name}}.{{jobid}}.log
#
# The Gate of tasks/multinode-comm-scaling.md:
#   flux batch scripts/tuolumne/run_ctest_mncs.flux <tag> '<serial regex>' '<hip regex or ->' ['<extra command>']
# The regexes are full, anchored ctest -R regexes.
#   1. ctest on the SERIAL regex (part "serial").
#   2. The extra command, if given, run as `bash -c "<extra command>"` from
#      build-tuolumne/ in the SERIAL environment (part "extra").
#   3. Unless the HIP regex is "-", ctest on it with the HIP environment of
#      systems/tuolumne/claude.md section 4 (part "hip").
# Each part echoes rc_<part>=<n>; the job exits 1 if any is non-zero. Each
# ctest LastTest.log is copied to
# build-tuolumne/ctest-mncs-<tag>-<part>.<jobid>.LastTest.log.
# The rank-to-GPU binding is the ctest registration's (run_cmake_tuolumne.sh).

if [ $# -lt 3 ] || [ $# -gt 4 ]; then
    echo "usage: flux batch $0 <tag> '<serial regex>' '<hip regex or ->' ['<extra command>']" >&2
    exit 2
fi
TAG=$1
REGEX_SERIAL=$2
REGEX_HIP=$3
EXTRA=${4:-}

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-multinode-comm-scaling
CANOPY_BUILD=${CANOPY_SRC}/build-tuolumne
# Inside a flux batch instance FLUX_JOB_ID is unset; the instance's jobid
# attribute is the batch job's ID.
JOBID=${FLUX_JOB_ID:-$(flux getattr jobid 2>/dev/null)}
if [ -n "${JOBID}" ]; then
    JOBID=$(FLUX_F58_FORCE_ASCII=1 flux job id --to=f58 "${JOBID}" 2>/dev/null || echo "${JOBID}")
fi
JOBID=${JOBID:-nojob}

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=8
# Cray static-TLS workaround (systems/tuolumne/claude.md). libsci_cray_mp's
# TLS block is 185 KB. glibc carves the whole static TLS, surplus included,
# out of every thread's stack, so the surplus stays small: at 2000000 a ROCr
# helper thread overflows its stack in start-up (tasks/multinode-comm-scaling.md, T4a).
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=524288

cd ${CANOPY_BUILD}

# Binaries the regexes select: each registered test name minus its _np_<n>.
list_binaries() {
    ctest -N -R "$1" | sed -n 's/^ *Test *#[0-9]*: *//p' |
        sed 's/_np_[0-9]*$//' | sort -u
}

echo "=== provenance ==="
echo "tag: ${TAG}"
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
spack env status
CC --version | head -n 3
echo "git HEAD: $(git -C ${CANOPY_SRC} rev-parse HEAD)"
echo "git status --porcelain -- src tests:"
git -C ${CANOPY_SRC} status --porcelain -- src tests
BINARIES=$(list_binaries "${REGEX_SERIAL}")
if [ "${REGEX_HIP}" != "-" ]; then
    BINARIES="${BINARIES} $(list_binaries "${REGEX_HIP}")"
fi
if [ -z "${BINARIES// /}" ]; then
    echo "binary: none registered for the regexes"
fi
for b in ${BINARIES}; do
    f=$(find ${CANOPY_BUILD}/tests -maxdepth 2 -name "$b" -type f | head -n 1)
    if [ -z "$f" ]; then
        echo "binary: $b MISSING"
    else
        echo "binary: ${f} $(stat -c '%y' ${f}) md5 $(md5sum ${f} | cut -d' ' -f1)"
    fi
done
echo "command: ctest --output-on-failure -R '${REGEX_SERIAL}'"
if [ -n "${EXTRA}" ]; then
    echo "command (extra): bash -c \"${EXTRA}\""
fi
if [ "${REGEX_HIP}" != "-" ]; then
    echo "command: ctest --output-on-failure -R '${REGEX_HIP}'"
else
    echo "command: HIP pass skipped"
fi
echo "=================="

status=0

ctest --output-on-failure -R "${REGEX_SERIAL}"
rc_serial=$?
echo "rc_serial=${rc_serial}"
cp Testing/Temporary/LastTest.log \
    ${CANOPY_BUILD}/ctest-mncs-${TAG}-serial.${JOBID}.LastTest.log
[ ${rc_serial} -ne 0 ] && status=1

if [ -n "${EXTRA}" ]; then
    echo "=== extra: ${EXTRA} ==="
    ( cd ${CANOPY_BUILD} && bash -c "${EXTRA}" )
    rc_extra=$?
    echo "rc_extra=${rc_extra}"
    [ ${rc_extra} -ne 0 ] && status=1
fi

if [ "${REGEX_HIP}" != "-" ]; then
    # HIP environment (systems/tuolumne/claude.md section 4).
    export MPICH_GPU_SUPPORT_ENABLED=1
    export GTL_HSA_VSMSG_CUTOFF_SIZE=4096
    export FI_CXI_ATS=0
    export HSA_XNACK=1
    export MPICH_SMP_SINGLE_COPY_MODE=NONE

    ctest --output-on-failure -R "${REGEX_HIP}"
    rc_hip=$?
    echo "rc_hip=${rc_hip}"
    cp Testing/Temporary/LastTest.log \
        ${CANOPY_BUILD}/ctest-mncs-${TAG}-hip.${JOBID}.LastTest.log
    [ ${rc_hip} -ne 0 ] && status=1
fi

echo "### gate status=${status}"
exit ${status}
