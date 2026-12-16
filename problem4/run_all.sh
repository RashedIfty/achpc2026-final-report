#!/bin/sh
# Build and run all measurements for Problem 4; outputs go to results/.
# The MacBook Air used for the report has no fan, so the script waits before the
# measurements to let the chip cool down.
set -e
cd "$(dirname "$0")"
mkdir -p results
make -s all

{
  date
  uname -srm
  if [ "$(uname -s)" = Darwin ]; then
    sysctl -n machdep.cpu.brand_string
    sysctl -n hw.model
    echo "P-cores: $(sysctl -n hw.perflevel0.physicalcpu), E-cores: $(sysctl -n hw.perflevel1.physicalcpu)"
    echo "memory: $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB"
    pmset -g | grep -i lowpowermode || true
    pmset -g batt | head -1
  fi
  cc --version | head -1
} > results/machine.txt

sleep "${COOLDOWN:-180}"
./clock > results/clock.txt
./peak  > results/peak.txt
./mm    > results/mm.txt

sleep "${COOLDOWN:-180}"
: > results/mm_threads.txt
for t in 1 2 4 6 8; do
  echo "OMP_NUM_THREADS=$t" >> results/mm_threads.txt
  OMP_NUM_THREADS=$t ./mm omp 1024 2048 4096 | tail -3 >> results/mm_threads.txt
done
./clock > results/clock_after.txt
cat results/*.txt
