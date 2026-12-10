ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc
SMPI = /polusfs/setenv/setup.SMPI
HOST = polus-c2-ib.bmc.hpc.cs.msu.ru
PYTHON = $(shell command -v python3 || command -v python)
RUNS = sm_results/r1.txt sm_results/r2.txt sm_results/r3.txt

.NOTPARALLEL:
.PHONY: run rate

run: $(RUNS)
	$(PYTHON) work_rate.py > sm_results/rate.txt
	cat sm_results/rate.txt $(RUNS) > sm_results/results.$$$$.tmp && mv sm_results/results.$$$$.tmp sm_results/results.txt
	cat sm_results/results.txt

rate:
	$(PYTHON) work_rate.py

mpi_cuda_sm: mpi_cuda_sm.cu Makefile
	$(NVCC) -O2 -arch=$(ARCH) -ccbin $(HOST_COMP) mpi_cuda_sm.cu -o $@

sm_results:
	mkdir -p "$@"

$(RUNS): sm_results/%.txt: mpi_cuda_sm sm_stats.py | sm_results
	@printf '%s\n' '#!/bin/bash' 'set -e' 'source "$(SMPI)"' 'export LC_ALL=C OMP_NUM_THREADS=1' \
		'dir="$(CURDIR)/sm_results/$*.$$LSB_JOBID"' 'mkdir "$$dir"' \
		'mpiexec env GPU_SM_TRACE="$$dir/trace.txt" "$(CURDIR)/mpi_cuda_sm" 1200 1800 1e-8 > "$$dir/solver.txt"' \
		'grep -Eq "^mode=mpi_cuda M=1200 N=1800 procs=1 gpus=1 .*iterations=2257 .*converged=1$$" "$$dir/solver.txt"' \
		'if command -v python3 >/dev/null; then py=python3; else py=python; fi' \
		'echo "run=$* job=$$LSB_JOBID" > "$$dir/summary.txt"' \
		'"$$py" "$(CURDIR)/sm_stats.py" "$$dir/trace.txt" >> "$$dir/summary.txt"' \
		'cp "$$dir/summary.txt" "$(CURDIR)/$@.$$LSB_JOBID.tmp" && mv "$(CURDIR)/$@.$$LSB_JOBID.tmp" "$(CURDIR)/$@"' \
		| bsub -K -q short -W 00:03 -m "$(HOST)" -n 1 -R 'span[hosts=1] affinity[core(1)]' \
		  -gpu 'num=1:mode=shared:j_exclusive=yes' -o "$(CURDIR)/sm_results/$*.%J.out" -e "$(CURDIR)/sm_results/$*.%J.err"
	@cat "$@"
