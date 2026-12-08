NVCC ?= nvcc
CXX ?= c++
CUDA_ARCH ?= sm_103
NVCCFLAGS ?= -O3 -std=c++17
OUT := build/$(CUDA_ARCH)
HEADERS := sumcheck.cuh fp64.cuh
OBJECTS := $(addprefix $(OUT)/,stage1.o stage2.o host.o sumcheck-check.o)
LIB_OBJECTS := $(addprefix $(OUT)/,stage1.o stage2.o host.o)

.PHONY: all host-check
all: $(OUT)/sumcheck-check $(OUT)/libakita_cuda.a

$(OUT)/sumcheck-check: $(OBJECTS)
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) $^ -o $@

$(OUT)/libakita_cuda.a: $(LIB_OBJECTS)
	$(NVCC) --lib $^ -o $@

$(OUT)/stage1.o: duplex.cuh kernel_common.cuh range_math.cuh workspace.cuh
$(OUT)/stage2.o: duplex.cuh kernel_common.cuh stage2_math.cuh workspace.cuh
$(OUT)/host.o: workspace.cuh
$(OUT)/sumcheck-check.o: range_math.cuh

$(OUT)/%.o: %.cu $(HEADERS)
	mkdir -p $(OUT)
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -c $< -o $@

host-check: host-check.cpp fp64.cuh stage2_math.cuh range_math.cuh
	mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror host-check.cpp -o build/host-check
	./build/host-check
