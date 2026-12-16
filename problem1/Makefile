# Build the FFT benchmark.  On macOS the Apple Accelerate (vDSP) reference is linked;
# on other systems it is left out automatically.
CC      ?= cc
CFLAGS  ?= -O3 -mcpu=native -std=c11 -Wall -Wextra
UNAME   := $(shell uname -s)
ifeq ($(UNAME),Darwin)
  LIBS  = -framework Accelerate -lm
else
  LIBS  = -lm
endif

all: fft fft_count

fft: fft.c
	$(CC) $(CFLAGS) -o $@ $< $(LIBS)

# Same program at other optimization levels (for the compiler-flag comparison)
fft_O0: fft.c
	$(CC) -O0 -std=c11 -o $@ $< $(LIBS)
fft_O2: fft.c
	$(CC) -O2 -std=c11 -o $@ $< $(LIBS)

# Instrumented build that counts real multiplications and additions
fft_count: fft.c
	$(CC) -O2 -std=c11 -DCOUNT_OPS -o $@ $< -lm

clean:
	rm -f fft fft_O0 fft_O2 fft_count results/*.bin

.PHONY: all clean
