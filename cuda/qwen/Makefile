NVCC ?= nvcc
CXX ?= c++
CUDA_ARCH ?= sm_103
AKITA_DIR ?= ../akita
OUT := build/$(CUDA_ARCH)

.PHONY: all host-check
all: $(OUT)/round.o $(OUT)/shout.o $(OUT)/trace.o $(OUT)/product.o $(OUT)/pcs.o $(OUT)/lookup.o $(OUT)/lookup-row.o $(OUT)/selector.o $(OUT)/projection.o $(OUT)/projection-proof.o

$(OUT)/round.o: round.cu round.cuh round_math.cuh $(AKITA_DIR)/fp64.cuh $(AKITA_DIR)/duplex.cuh $(AKITA_DIR)/proof_wire.cuh
	mkdir -p $(OUT)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(AKITA_DIR) -c $< -o $@

$(OUT)/shout.o: shout.cu shout.cuh round_math.cuh $(AKITA_DIR)/fp64.cuh
	mkdir -p $(OUT)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(AKITA_DIR) -c $< -o $@

host-check: $(OUT)/round-check
	$(OUT)/round-check

$(OUT)/round-check: round-check.cpp round_math.cuh $(AKITA_DIR)/fp64.cuh
	mkdir -p $(OUT)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -I$(AKITA_DIR) $< -o $@

$(OUT)/projection-proof.o: projection-proof.cu projection.cuh product.cuh $(AKITA_DIR)/duplex.cuh
	mkdir -p $(OUT)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(AKITA_DIR) -c $< -o $@

$(OUT)/projection.o: projection.cu projection.cuh round.cuh $(AKITA_DIR)/fp64.cuh
	mkdir -p $(OUT)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(AKITA_DIR) -c $< -o $@

$(OUT)/selector.o: selector.cu selector.cuh shout.cuh $(AKITA_DIR)/duplex.cuh
	mkdir -p $(OUT)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(AKITA_DIR) -c $< -o $@

$(OUT)/lookup-row.o: lookup-row.cu lookup-row.cuh lookup.cuh $(AKITA_DIR)/duplex.cuh
	mkdir -p $(OUT)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(AKITA_DIR) -c $< -o $@

$(OUT)/lookup.o: lookup.cu lookup.cuh product.cuh round.cuh $(AKITA_DIR)/fp64.cuh
	mkdir -p $(OUT)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(AKITA_DIR) -c $< -o $@

$(OUT)/pcs.o: pcs.cu pcs.cuh shout.cuh $(AKITA_DIR)/dense_opening.cuh $(AKITA_DIR)/field_digest.cuh
	mkdir -p $(OUT)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(AKITA_DIR) -c $< -o $@

$(OUT)/product.o: product.cu product.cuh round.cuh round_math.cuh $(AKITA_DIR)/fp64.cuh $(AKITA_DIR)/duplex.cuh
	mkdir -p $(OUT)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(AKITA_DIR) -c $< -o $@

$(OUT)/trace.o: trace.cu trace.cuh
	mkdir -p $(OUT)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -c $< -o $@

.PHONY: device-check
device-check: $(OUT)/round-device-check

$(OUT)/round-device-check: round-device-check.cu $(OUT)/round.o $(OUT)/shout.o $(OUT)/product.o $(OUT)/lookup.o $(OUT)/lookup-row.o $(OUT)/selector.o $(OUT)/projection.o $(OUT)/projection-proof.o
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(AKITA_DIR) $^ -o $@

# Build the same native Akita backend as wip, with the grouped Qwen inlet.
AKITA_REV := a9bb9475acbe2c07cc0f63c68981f02d82608ee3
GROUPED_AKITA := $(CURDIR)/build/akita-grouped
GROUPED_STAMP := $(GROUPED_AKITA)/.ready

.PHONY: prepare-akita grouped-akita
prepare-akita: $(GROUPED_STAMP)

$(GROUPED_STAMP): akita-grouped.patch Makefile
	mkdir -p "$(GROUPED_AKITA)"
	/bin/bash -o pipefail -c 'git -C ../.. archive $(AKITA_REV):cuda/akita | tar -x -C "$(GROUPED_AKITA)"'
	cd "$(GROUPED_AKITA)" && patch -f -p1 < "$(CURDIR)/akita-grouped.patch"
	touch "$@"

grouped-akita: prepare-akita
	$(MAKE) -C "$(GROUPED_AKITA)" CUDA_ARCH=$(CUDA_ARCH) NVCC="$(NVCC)" build/$(CUDA_ARCH)/libakita_cuda.a

.PHONY: akita-bench
akita-bench: grouped-akita
	mkdir -p "$(OUT)"
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I"$(GROUPED_AKITA)" akita-bench.cu \
		"$(GROUPED_AKITA)/build/$(CUDA_ARCH)/libakita_cuda.a" -o "$(OUT)/akita-bench"

.PHONY: trace-check
trace-check: $(OUT)/trace-check

$(OUT)/trace-check: trace-check.cu trace.cuh $(OUT)/trace.o
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) trace-check.cu $(OUT)/trace.o -lcublas -o $@
