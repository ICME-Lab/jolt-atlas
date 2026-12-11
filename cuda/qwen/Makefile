NVCC ?= nvcc
CUDA_ARCH ?= sm_103
OUT := build/$(CUDA_ARCH)
GROUPED_AKITA := $(CURDIR)/build/akita-grouped
GROUPED_STAMP := $(GROUPED_AKITA)/.ready

.PHONY: all
all: $(OUT)/libqwen_cuda.a

$(OUT)/libqwen_cuda.a: $(OUT)/attention.o $(OUT)/selector.o $(OUT)/product.o $(OUT)/pcs.o $(OUT)/forward.o $(OUT)/lookup.o $(OUT)/layer.o $(OUT)/attention-proof.o $(OUT)/scores.o $(OUT)/relations.o $(OUT)/claims.o $(OUT)/projection-proof.o $(OUT)/maximum.o $(OUT)/native.o $(OUT)/arithmetic.o
	ar rcs $@ $^

$(OUT)/attention.o: attention.cu attention.cuh projection.cuh digits.cuh
	mkdir -p "$(OUT)"
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -c $< -o $@

$(OUT)/forward.o: forward.cu forward.cuh projection.cuh attention.cuh digits.cuh
	mkdir -p "$(OUT)"
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -c $< -o $@

$(OUT)/native.o: native.cu native.cuh forward.cuh
	mkdir -p "$(OUT)"
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -c $< -o $@

$(OUT)/selector.o: selector.cu selector.cuh $(GROUPED_STAMP)
$(OUT)/product.o: product.cu product.cuh operand.cuh selector.cuh $(GROUPED_STAMP)
$(OUT)/pcs.o: pcs.cu pcs.cuh $(GROUPED_STAMP)
$(OUT)/lookup.o: lookup.cu lookup.cuh product.cuh selector.cuh $(GROUPED_STAMP)
$(OUT)/attention-proof.o: attention-proof.cu attention-proof.cuh product.cuh $(GROUPED_STAMP)
$(OUT)/scores.o: scores.cu scores.cuh product.cuh $(GROUPED_STAMP)
$(OUT)/maximum.o: maximum.cu maximum.cuh layer.cuh $(GROUPED_STAMP)
$(OUT)/projection-proof.o: projection-proof.cu projection-proof.cuh operand.cuh layer.cuh $(GROUPED_STAMP)
$(OUT)/claims.o: claims.cu claims.cuh layer.cuh $(GROUPED_STAMP)
$(OUT)/relations.o: relations.cu relations.cuh layer.cuh $(GROUPED_STAMP)
$(OUT)/arithmetic.o: arithmetic.cu arithmetic.cuh layer.cuh native.cuh $(GROUPED_STAMP)
$(OUT)/layer.o: layer.cu layer.cuh forward.cuh lookup.cuh pcs.cuh attention-proof.cuh scores.cuh relations.cuh claims.cuh projection-proof.cuh maximum.cuh $(GROUPED_STAMP)

$(OUT)/selector.o $(OUT)/product.o $(OUT)/pcs.o $(OUT)/lookup.o $(OUT)/layer.o $(OUT)/attention-proof.o $(OUT)/scores.o $(OUT)/relations.o $(OUT)/claims.o $(OUT)/projection-proof.o $(OUT)/maximum.o $(OUT)/arithmetic.o:
	mkdir -p "$(OUT)"
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -MMD -MP -I"$(CURDIR)/build/akita-grouped" -c $< -o $@

# Build the same native Akita backend as wip, with the grouped Qwen inlet.
AKITA_REV := a9bb9475acbe2c07cc0f63c68981f02d82608ee3

.PHONY: prepare-akita grouped-akita
prepare-akita: $(GROUPED_STAMP)

$(GROUPED_STAMP): akita-grouped.patch akita-workspace.patch akita-onehot-width.patch akita-staged-commit.patch akita-carry-timing.patch akita-range-width.rs Makefile
	mkdir -p "$(GROUPED_AKITA)"
	/bin/bash -o pipefail -c 'git -C ../.. archive $(AKITA_REV):cuda/akita | tar -x -C "$(GROUPED_AKITA)"'
	cd "$(GROUPED_AKITA)" && patch -f -p1 < "$(CURDIR)/akita-grouped.patch"
	cd "$(GROUPED_AKITA)" && patch -f -p1 < "$(CURDIR)/akita-workspace.patch"
	cd "$(GROUPED_AKITA)" && patch -f -p1 < "$(CURDIR)/akita-onehot-width.patch"
	cd "$(GROUPED_AKITA)" && patch -f -p1 < "$(CURDIR)/akita-staged-commit.patch"
	cd "$(GROUPED_AKITA)" && patch -f -p1 < "$(CURDIR)/akita-carry-timing.patch"
	cp akita-range-width.rs "$(GROUPED_AKITA)/"
	touch "$@"

grouped-akita: prepare-akita
	$(MAKE) -C "$(GROUPED_AKITA)" CUDA_ARCH=$(CUDA_ARCH) NVCC="$(NVCC)" build/$(CUDA_ARCH)/libakita_cuda.a

.PHONY: akita-bench
akita-bench: grouped-akita
	mkdir -p "$(OUT)"
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I"$(GROUPED_AKITA)" akita-bench.cu \
		"$(GROUPED_AKITA)/build/$(CUDA_ARCH)/libakita_cuda.a" -o "$(OUT)/akita-bench"


.PHONY: components-check
components-check: $(OUT)/components-check

$(OUT)/components-check: components-check.cu $(OUT)/libqwen_cuda.a grouped-akita
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I"$(GROUPED_AKITA)" $< \
		$(OUT)/libqwen_cuda.a "$(GROUPED_AKITA)/build/$(CUDA_ARCH)/libakita_cuda.a" -lcublas -o $@

-include $(wildcard $(OUT)/*.d)

.PHONY: prove
prove: $(OUT)/qwen-prove

$(OUT)/qwen-prove: prove.cu $(OUT)/libqwen_cuda.a grouped-akita
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I"$(GROUPED_AKITA)" $< \
		$(OUT)/libqwen_cuda.a "$(GROUPED_AKITA)/build/$(CUDA_ARCH)/libakita_cuda.a" -lcublas -o $@
