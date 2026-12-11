#!/bin/bash
# flux: --job-name=canopy-ctest-opt1-t3s1
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=15m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-optimizations1/build-tuolumne/{{name}}.{{jobid}}.log
#
# Step 1 of T3 in tasks/optimizations1.md:
#   flux batch scripts/tuolumne/run_ctest_opt1_t3_step1.flux
# Runs Canopy_Test_DownwardSweep_MPI_SERIAL at np 1-2 (csrMatchesPlan
# against the host stage 5) and copies LastTest.log to
# build-tuolumne/ctest-opt1-t3s1-serial.<jobid>.LastTest.log.
# The rank binding is the ctest registration's (run_cmake_tuolumne.sh).

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-optimizations1
CANOPY_BUILD=${CANOPY_SRC}/build-tuolumne
JOBID=${FLUX_JOB_ID:-nojob}

export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=8
# Cray static-TLS workaround (systems/tuolumne/claude.md).
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000

REGEX_SERIAL='^Canopy_Test_DownwardSweep_MPI_SERIAL_np_[12]$'

echo "=== provenance ==="
echo "tag: t3s1"
echo "jobid: ${JOBID}"
echo "host: $(hostname)"
spack env status
CC --version | head -n 3
echo "git HEAD: $(git -C ${CANOPY_SRC} rev-parse HEAD)"
echo "git status --porcelain -- src tests:"
git -C ${CANOPY_SRC} status --porcelain -- src tests
b=Canopy_Test_DownwardSweep_MPI_SERIAL
f=$(find ${CANOPY_BUILD}/tests -maxdepth 2 -name "$b" -type f | head -n 1)
if [ -z "$f" ]; then
    echo "binary: $b MISSING"
else
    echo "binary: ${f} $(stat -c '%y' ${f}) md5 $(md5sum ${f} | cut -d' ' -f1)"
fi
echo "command: ctest --output-on-failure -R '${REGEX_SERIAL}'"
echo "=================="

cd ${CANOPY_BUILD}
ctest --output-on-failure -R "${REGEX_SERIAL}"
rc_serial=$?
cp Testing/Temporary/LastTest.log \
    ${CANOPY_BUILD}/ctest-opt1-t3s1-serial.${JOBID}.LastTest.log

echo "rc_serial=${rc_serial}"
exit ${rc_serial}
