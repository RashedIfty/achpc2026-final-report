CC     ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

cachesim: cachesim.c
	$(CC) $(CFLAGS) -o $@ $<

# Reproduce the files in results/
run: cachesim
	./cachesim     > results/cachesim_256.txt
	./cachesim 264 > results/cachesim_264.txt

clean:
	rm -f cachesim

.PHONY: run clean
