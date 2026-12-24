CXXFLAGS ?= -O2 -std=c++11

STEPS ?= 3000
PARTICLES ?= 64
BOUNDARY ?= bounded
TEMPERATURE ?= 1.0
DENSITY ?= 0.95
CUTOFF ?= 2.5
PAIR_RADIUS ?= 3.2
UPDATE_INTERVAL ?= 10

.PHONY: all run
all: out/bin/md1 out/bin/md2 out/bin/md3

out/bin:
	mkdir -p $@

out/bin/%: notebooks/%.cpp notebooks/trajectory.h | out/bin
	$(CXX) $(CXXFLAGS) $< -o $@

COMMON = "$(BOUNDARY)" "$(STEPS)" "$(PARTICLES)"
THERMAL = "$(DENSITY)" "$(TEMPERATURE)"

run: all
	@set -e; cd out; \
	run=$$(mktemp -d run.XXXXXXXX); \
	echo "Generating trajectories in out/$$run"; \
	cd "$$run"; \
	../bin/md1 $(COMMON) "$(TEMPERATURE)"; \
	../bin/md2 $(COMMON) $(THERMAL); \
	../bin/md3 $(COMMON) $(THERMAL) "$(CUTOFF)" "$(PAIR_RADIUS)" "$(UPDATE_INTERVAL)"; \
	mv md1.dat md2.dat md3.dat ..; \
	cd ..; rmdir "$$run"
