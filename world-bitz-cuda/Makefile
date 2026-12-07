NVCC ?= nvcc
CUDA_ARCH ?= sm_100
NVCCFLAGS ?= -O3 -std=c++17

gkr-bench: bench.cu gkr.cu gkr.cuh kernels.cuh shake.cuh vendor/flock/f128.cuh vendor/flock/lookahead.cuh vendor/requant/finish_round.cuh
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -code=$(CUDA_ARCH) bench.cu gkr.cu -o $@

.PHONY: clean
clean:
	rm -f gkr-bench
