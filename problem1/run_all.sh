#!/bin/sh
# Build everything, run all measurements and store the output in results/.
set -e
cd "$(dirname "$0")"
mkdir -p results
make -s all fft_O0 fft_O2

{
  echo "date: $(date)"
  uname -srm
  if [ "$(uname -s)" = Darwin ]; then
    sysctl -n machdep.cpu.brand_string
    sysctl -n hw.model
    echo "memory: $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB"
  else
    lscpu | head -20
  fi
  cc --version | head -1
} > results/machine.txt

./fft_count                > results/opcount.txt
./fft                      > results/main_O3.txt
./fft_O2                   > results/main_O2.txt
./fft_O0                   > results/main_O0.txt
./fft scale                > results/scale_O3.txt
python3 verify_numpy.py    > results/numpy.txt
cat results/*.txt
