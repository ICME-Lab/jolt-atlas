NVCC ?= nvcc
CXX ?= c++
CUDA_ARCH ?= sm_103
NVCCFLAGS ?= -O3 -std=c++17
OUT := build/$(CUDA_ARCH)

.PHONY: all host-check
all: $(OUT)/stage2-check

$(OUT)/stage2-check: stage2.cu stage2-check.cu sumcheck.cuh duplex.cuh fp64.cuh stage2_math.cuh
	mkdir -p $(OUT)
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) stage2.cu stage2-check.cu -o $@

host-check: host-check.cpp fp64.cuh stage2_math.cuh
	mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror host-check.cpp -o build/host-check
	./build/host-check
