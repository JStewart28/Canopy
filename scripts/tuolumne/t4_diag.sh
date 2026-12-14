#!/bin/bash
# T4 diagnostic: backtrace of the pre-test segfault of the CartesianTaylor
# SERIAL binary at 8 threads, and which OpenMP setting avoids it. Run from
# build-tuolumne/ as the Gate's extra command.
B=$PWD/tests/Canopy_Test_CartesianTaylor_SERIAL
F=--gtest_filter=cartesian_taylor.index_map_bijection
rate() {
    fails=0
    for i in $(seq 1 10); do
        env "$@" OMP_NUM_THREADS=8 $B $F --kokkos-num-threads=8 > /dev/null 2>&1 || fails=$((fails+1))
    done
    echo "=== $*: $fails of 10 failed ==="
}
ulimit -S -c 0
rate OMP_PROC_BIND=close
rate OMP_PROC_BIND=false
rate OMP_PROC_BIND=spread
rate OMP_PLACES=threads
rate OMP_WAIT_POLICY=ACTIVE
rate OMP_STACKSIZE=1G
rate OMP_DISPLAY_ENV=false OMP_PLACES= OMP_PROC_BIND=
rate HIP_VISIBLE_DEVICES=0
rate ROCR_VISIBLE_DEVICES=0
echo "=== core backtrace ==="
D=$(mktemp -d /var/tmp/t4core.XXXX)
cd "$D" && ulimit -S -c unlimited
for i in 1 2 3 4 5 6; do
    OMP_NUM_THREADS=8 $B $F --kokkos-num-threads=8 > /dev/null 2>&1
    c=$(ls -t "$D"/*core* 2>/dev/null | head -1)
    if [ -n "$c" ]; then
        gdb -q -batch -ex "info threads" -ex "thread apply all bt 12" $B "$c" 2>&1 \
            | grep -vE "debuginfo|yum --enable|Dwarf Error|libz.so.1" | head -200
        break
    fi
done
cd / && rm -rf "$D"
exit 0
