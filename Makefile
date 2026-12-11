# Build all binaries into build/.
#   make            pf_track (OpenMP), pf_track_mpi (MPI + OpenMP), pf_track_mt (multi-target), pf_dump, tests,
#                   placement_farm (sensor-placement task farm)
#   make check-mpi  local correctness check (scripts/check_mpi.sh)
#   make check-mt   multi-target check (scripts/check_mt.sh)
#
# Cluster (julia): module load OpenMPI/4.1.5-GCC-12.3.0 && make
# macOS (Apple clang has no bundled OpenMP): brew install open-mpi libomp && make
# The Slurm scripts call the compiler directly with the same flags, so the
# published OpenMP results do not depend on this file.

CC      ?= gcc
MPICC   ?= mpicc
CFLAGS  ?= -O3 -march=native -std=c11 -Wall
LDLIBS  ?= -lm

ifeq ($(shell uname -s),Darwin)
  LIBOMP  ?= $(shell brew --prefix libomp 2>/dev/null)
  CC      := clang
  OMPFLAGS = -Xpreprocessor -fopenmp -I$(LIBOMP)/include
  OMPLIBS  = -L$(LIBOMP)/lib -lomp
else
  OMPFLAGS = -fopenmp
  OMPLIBS  =
endif

BIN = build/pf_track build/pf_track_mpi build/pf_track_mt build/pf_dump build/test_resample build/test_resample_mpi \
      build/placement_farm

all: $(BIN)

build:
	mkdir -p build

build/pf_track: src/pf_track.c | build
	$(CC) $(CFLAGS) $(OMPFLAGS) $< $(OMPLIBS) $(LDLIBS) -o $@

# world (truth, radars, measurements, prior) as CSV for the Stone Soup comparison
build/pf_dump: src/pf_dump.c src/pf_driver.h src/pf_model.h src/pf_physics.inc | build
	$(CC) $(CFLAGS) $< $(LDLIBS) -o $@

build/test_resample: src/test/test_resample.c src/pf_track.c | build
	$(CC) $(CFLAGS) $(OMPFLAGS) $< $(OMPLIBS) $(LDLIBS) -o $@

build/pf_track_mpi: src/pf_track_mpi.c src/pf_track.c | build
	$(MPICC) $(CFLAGS) $(OMPFLAGS) $< $(OMPLIBS) $(LDLIBS) -o $@

build/pf_track_mt: src/pf_track_mt.c src/pf_track_mpi.c src/pf_track.c | build
	$(MPICC) $(CFLAGS) $(OMPFLAGS) $< $(OMPLIBS) $(LDLIBS) -o $@

build/test_resample_mpi: src/test/test_resample_mpi.c src/pf_track_mpi.c src/pf_track.c | build
	$(MPICC) $(CFLAGS) $(OMPFLAGS) $< $(OMPLIBS) $(LDLIBS) -o $@

build/placement_farm: src/placement_farm.c src/pf_track.c | build
	$(MPICC) $(CFLAGS) $(OMPFLAGS) $< $(OMPLIBS) $(LDLIBS) -o $@

check-mpi: all
	scripts/check_mpi.sh

check-mt: all
	scripts/check_mt.sh

clean:
	rm -f $(BIN)

.PHONY: all check-mpi check-mt clean
