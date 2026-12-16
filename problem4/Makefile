# Matrix multiplication benchmark (Problem 4).
# On macOS, Apple clang needs Homebrew's libomp for OpenMP (brew install libomp).
CC      ?= cc
CFLAGS  ?= -O3 -mcpu=native -std=c11 -Wall -Wextra
UNAME   := $(shell uname -s)
ifeq ($(UNAME),Darwin)
  OMPDIR  ?= $(shell brew --prefix libomp 2>/dev/null)
  OMPFLAG  = -Xpreprocessor -fopenmp -I$(OMPDIR)/include
  OMPLIB   = -L$(OMPDIR)/lib -lomp
else
  OMPFLAG  = -fopenmp
  OMPLIB   = -fopenmp
endif

all: mm peak clock

mm: mm.c
	$(CC) $(CFLAGS) $(OMPFLAG) -o $@ $< $(OMPLIB) -lm

peak: peak.c
	$(CC) $(CFLAGS) $(OMPFLAG) -o $@ $< $(OMPLIB)

clean:
	rm -f mm peak clock

.PHONY: all clean

clock: clock.c
	$(CC) -O2 -std=c11 -o $@ $<
