NVCC ?= nvcc
CXX ?= c++
CUDA_ARCH ?= sm_103
NVCCFLAGS ?= -O3 -std=c++17
OUT := build/$(CUDA_ARCH)
HEADERS := sumcheck.cuh fp64.cuh
OPENING_OBJECTS := $(addprefix $(OUT)/,stage1.o stage2.o stage3.o physical.o grinding.o opening.o fold_prefix.o eor.o witness.o terminal.o fold_response.o fold_search.o opening_wire.o)
OBJECTS := $(OPENING_OBJECTS) $(OUT)/sumcheck-check.o
LIB_OBJECTS := $(OPENING_OBJECTS) $(addprefix $(OUT)/,commitment.o commitment_handoff.o recursive_fold.o)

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
$(OUT)/eor.o: eor.cuh duplex.cuh kernel_common.cuh opening_kernels.cuh proof_wire.cuh
$(OUT)/witness.o: witness.cuh commitment_math.cuh kernel_common.cuh
$(OUT)/terminal.o: terminal.cuh duplex.cuh physical_math.cuh
$(OUT)/fold_response.o: fold_response.cuh commitment_math.cuh kernel_common.cuh
$(OUT)/fold_search.o: fold_search.cuh sparse_rank.cuh sparse_roots.cuh fold_response.cuh duplex.cuh opening_kernels.cuh physical_math.cuh proof_wire.cuh
$(OUT)/opening_wire.o: opening_wire.cuh
$(OUT)/recursive_fold.o $(OUT)/commitment-check.o: recursive_fold.cuh witness.cuh commitment_handoff.cuh fold_prefix.cuh
$(OUT)/sumcheck-check.o: stage3.cuh range_math.cuh fold_prefix.cuh opening.cuh physical_math.cuh eor.cuh terminal.cuh witness.cuh fold_response.cuh fold_search.cuh opening_wire.cuh

$(OUT)/%.o: %.cu $(HEADERS)
	mkdir -p $(OUT)
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -c $< -o $@

host-check: host-check.cpp sparse_rank.cuh fp64.cuh physical_math.cuh stage2_math.cuh range_math.cuh commitment_math.cuh
	mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror host-check.cpp -o build/host-check
	./build/host-check
