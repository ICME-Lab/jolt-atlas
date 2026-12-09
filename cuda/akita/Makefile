NVCC ?= nvcc
CXX ?= c++
CUDA_ARCH ?= sm_103
NVCCFLAGS ?= -O3 -std=c++17
OUT := build/$(CUDA_ARCH)
HEADERS := sumcheck.cuh fp64.cuh opening_timing.cuh
OPENING_OBJECTS := $(addprefix $(OUT)/,stage1.o stage2.o stage3.o physical.o grinding.o opening.o fold_prefix.o eor.o witness.o terminal.o fold_response.o fold_search.o opening_wire.o terminal_opening.o coefficient_packing.o scheduled_stage3.o)
OBJECTS := $(OPENING_OBJECTS) $(OUT)/sumcheck-check.o
LIB_OBJECTS := $(OPENING_OBJECTS) $(addprefix $(OUT)/,commitment.o commitment_handoff.o recursive_fold.o ring_weights.o opening_graph.o inner_quotient.o opening_layout.o reduced_relation.o lifted_relation.o dense_opening.o)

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
$(OUT)/commitment-check.o: fold_prefix.cuh stage3.cuh opening_graph.cuh opening_layout.cuh dense_opening.cuh
$(OUT)/commitment_handoff.o: commitment.cuh opening_kernels.cuh proof_wire.cuh field_digest.cuh

$(OUT)/stage1.o: duplex.cuh kernel_common.cuh range_math.cuh workspace.cuh
$(OUT)/stage2.o: duplex.cuh kernel_common.cuh stage2_math.cuh workspace.cuh opening_kernels.cuh opening.cuh physical_math.cuh
$(OUT)/scheduled_stage3.o: scheduled_stage3.cuh stage3.cuh opening_layout.cuh kernel_common.cuh
$(OUT)/stage3.o: scheduled_stage3.cuh stage3.cuh fold_prefix.cuh duplex.cuh kernel_common.cuh proof_wire.cuh workspace.cuh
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
$(OUT)/coefficient_packing.o: coefficient_packing.cuh fold_response.cuh kernel_common.cuh commitment_math.cuh
$(OUT)/terminal_opening.o: terminal_opening.cuh eor.cuh fold_search.cuh field_digest.cuh kernel_common.cuh commitment_math.cuh opening_wire.cuh terminal.cuh
$(OUT)/opening_wire.o: opening_wire.cuh
$(OUT)/opening_graph.o: opening_graph.cuh recursive_fold.cuh terminal_opening.cuh duplex.cuh
$(OUT)/reduced_relation.o: reduced_relation.cuh opening_layout.cuh kernel_common.cuh
$(OUT)/lifted_relation.o: lifted_relation.cuh opening_layout.cuh kernel_common.cuh
$(OUT)/dense_opening.o: dense_opening.cuh opening_layout.cuh opening_graph.cuh commitment_math.cuh
$(OUT)/opening_layout.o: opening_layout.cuh opening_graph.cuh inner_quotient.cuh scheduled_stage3.cuh duplex.cuh field_digest.cuh
$(OUT)/inner_quotient.o: inner_quotient.cuh commitment.cuh fold_response.cuh
$(addprefix $(OUT)/,dense_opening.o opening_layout.o recursive_fold.o opening_graph.o lifted_relation.o reduced_relation.o scheduled_stage3.o ring_weights.o): commitment.cuh fold_response.cuh coefficient_packing.cuh
$(OUT)/ring_weights.o: ring_weights.cuh commitment_handoff.cuh kernel_common.cuh
$(addprefix $(OUT)/,dense_opening.o lifted_relation.o opening_graph.o opening_layout.o reduced_relation.o recursive_fold.o ring_weights.o scheduled_stage3.o): commitment_handoff.cuh opening.cuh
$(OUT)/recursive_fold.o $(OUT)/commitment-check.o: ring_weights.cuh recursive_fold.cuh coefficient_packing.cuh inner_quotient.cuh reduced_relation.cuh lifted_relation.cuh witness.cuh commitment_handoff.cuh fold_prefix.cuh
$(OUT)/sumcheck-check.o: coefficient_packing.cuh stage3.cuh range_math.cuh fold_prefix.cuh opening.cuh physical_math.cuh eor.cuh terminal.cuh terminal_opening.cuh witness.cuh fold_response.cuh fold_search.cuh opening_wire.cuh

$(OUT)/%.o: %.cu $(HEADERS)
	mkdir -p $(OUT)
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) -c $< -o $@

host-check: host-check.cpp sparse_rank.cuh fp64.cuh physical_math.cuh stage2_math.cuh range_math.cuh commitment_math.cuh
	mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror host-check.cpp -o build/host-check
	./build/host-check
