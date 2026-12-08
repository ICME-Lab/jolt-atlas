NVCC ?= nvcc
CXX ?= c++
CUDA_ARCH ?= sm_103
NVCCFLAGS ?= -O3 -std=c++17
OUT := build/$(CUDA_ARCH)
HEADERS := sumcheck.cuh fp64.cuh
OBJECTS := $(addprefix $(OUT)/,stage1.o stage2.o stage3.o physical.o grinding.o opening.o fold_prefix.o sumcheck-check.o)
LIB_OBJECTS := $(addprefix $(OUT)/,stage1.o stage2.o stage3.o physical.o grinding.o opening.o fold_prefix.o commitment.o commitment_handoff.o)

.PHONY: all host-check
all: $(OUT)/sumcheck-check $(OUT)/commitment-check $(OUT)/libakita_cuda.a

$(OUT)/sumcheck-check: $(OBJECTS)
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) $^ -o $@

$(OUT)/commitment-check: $(LIB_OBJECTS) $(OUT)/commitment-check.o
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) $^ -o $@

$(OUT)/libakita_cuda.a: $(LIB_OBJECTS)
	$(NVCC) --lib $^ -o $@

$(OUT)/commitment.o $(OUT)/commitment-check.o: commitment.cuh commitment_math.cuh
$(OUT)/commitment.o: kernel_common.cuh
$(OUT)/commitment_handoff.o $(OUT)/commitment-check.o: commitment_handoff.cuh opening.cuh
$(OUT)/commitment_handoff.o $(OUT)/commitment-check.o: duplex.cuh
$(OUT)/commitment-check.o: fold_prefix.cuh stage3.cuh
$(OUT)/commitment_handoff.o: commitment.cuh opening_kernels.cuh proof_wire.cuh

$(OUT)/stage1.o: duplex.cuh kernel_common.cuh range_math.cuh workspace.cuh
$(OUT)/stage2.o: duplex.cuh kernel_common.cuh stage2_math.cuh workspace.cuh opening_kernels.cuh opening.cuh physical_math.cuh
$(OUT)/stage3.o: stage3.cuh fold_prefix.cuh duplex.cuh kernel_common.cuh proof_wire.cuh workspace.cuh
$(OUT)/fold_prefix.o: stage3.cuh fold_prefix.cuh opening.cuh opening_kernels.cuh duplex.cuh kernel_common.cuh proof_wire.cuh workspace.cuh
$(OUT)/opening.o: opening.cuh opening_kernels.cuh duplex.cuh proof_wire.cuh workspace.cuh
$(OUT)/stage1.o $(OUT)/physical.o $(OUT)/grinding.o: opening_kernels.cuh opening.cuh physical_math.cuh
$(OUT)/physical.o: kernel_common.cuh physical_math.cuh workspace.cuh
$(OUT)/grinding.o: duplex.cuh workspace.cuh
$(OUT)/sumcheck-check.o: stage3.cuh range_math.cuh fold_prefix.cuh opening.cuh physical_math.cuh

$(OUT)/%.o: %.cu $(HEADERS)
	mkdir -p $(OUT)
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -c $< -o $@

host-check: host-check.cpp fp64.cuh physical_math.cuh stage2_math.cuh range_math.cuh commitment_math.cuh
	mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror host-check.cpp -o build/host-check
	./build/host-check
