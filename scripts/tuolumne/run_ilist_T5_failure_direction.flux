#!/bin/bash
# flux: --job-name=canopy-ilist-t5-faildir
# flux: --nodes=1
# flux: --exclusive
# flux: --time-limit=15m
# flux: -q pdebug
# flux: --bank=unm
# flux: --output=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-ilist-build/build-tuolumne/{{name}}.{{jobid}}.log
#
# T5 of tasks/opt-ilist-build.md, failure direction: runs
# DownwardSweepTwoScale.rootWidthQuantizationRetainsCache from a SERIAL
# binary built with a deliberately width-blind operator-cache key (max_d in
# place of unit_w[max_d]) and a no-op eviction, copied aside to
# build-tuolumne/t5_failure_direction/. The test is expected to FAIL.

source /usr/workspace/stewartj/spack/share/spack/setup-env.sh
spack env activate ${HOME}/spack_envs/tuolumne_trilinos

CANOPY_SRC=/g/g20/stewartj/research-bridges/canopy-dev/Canopy-opt-ilist-build
BIN=${CANOPY_SRC}/build-tuolumne/t5_failure_direction/Canopy_Test_DownwardSweep_MPI_SERIAL_broken

export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000
export OMP_NUM_THREADS=1

echo "=== provenance ==="
echo "host: $(hostname)"
echo "binary: ${BIN} $(stat -c '%y' ${BIN}) md5 $(md5sum ${BIN} | cut -d' ' -f1)"
echo "=================="

rc_all=0
for np in 1 2; do
    echo "### np ${np}"
    flux run --ntasks ${np} --nodes=1 --exclusive --cores-per-task=1 \
        ${BIN} --gtest_filter='DownwardSweepTwoScale.rootWidthQuantizationRetainsCache'
    rc=$?
    echo "### np ${np} rc=${rc}"
    [ ${rc} -ne 0 ] && rc_all=1
done
# Success of this job means the test failed at every rank count.
echo "rc_all=${rc_all}"
exit 0
