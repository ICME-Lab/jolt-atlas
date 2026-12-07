NVCC ?= nvcc
CUDA_ARCH ?= sm_100
NVCCFLAGS ?= -O3 -std=c++17
CUDA_VARCH := $(patsubst sm_%,compute_%,$(CUDA_ARCH))
BINARY := build/$(CUDA_ARCH)/gkr-bench
GKR_VARIANTS := baseline fold-tables shared-xor dense-tiles combined
HEADERS := ligerito.cuh ligerito_kernels.cuh blake3.cuh vendor/flock/ntt_f128.cuh vendor/flock/ntt_host.hpp vendor/flock/ntt_transpose.cuh ring.cuh post.cuh post_blake3.cuh columns.cuh gkr.cuh kernels.cuh shake.cuh vendor/flock/f128.cuh

.PHONY: all gkr-bench gkr-variants clean
all: gkr-bench
gkr-bench: $(BINARY)

$(BINARY): bench.cu gkr.cu ligerito.cu $(HEADERS) Makefile
	@mkdir -p $(@D)
	@printf '%s\n' '#include "vendor/flock/f128.cuh"' \
	    '__global__ void probe(u64* p) { *p = clmad_lo(p[0], p[1], p[2]); }' | \
	    (cat > $(@D)/clmad.cu && $(NVCC) -I. -arch=$(CUDA_VARCH) -code=$(CUDA_ARCH) -c -o $(@D)/clmad.o $(@D)/clmad.cu) || \
	    { echo "The selected target requires a CUDA toolchain with PTX clmad (CUDA 13.3+)." >&2; exit 1; }
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_VARCH) -code=$(CUDA_ARCH) bench.cu gkr.cu ligerito.cu -o $@

gkr-variants: $(addprefix $(BINARY)-,$(GKR_VARIANTS))

$(BINARY)-baseline: VARIANT = 0
$(BINARY)-fold-tables: VARIANT = 1
$(BINARY)-shared-xor: VARIANT = 2
$(BINARY)-dense-tiles: VARIANT = 4
$(BINARY)-combined: VARIANT = 7

$(addprefix $(BINARY)-,$(GKR_VARIANTS)): bench.cu gkr.cu ligerito.cu $(HEADERS) Makefile
	@mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) -lineinfo -arch=$(CUDA_VARCH) -code=$(CUDA_ARCH) \
	    -DBITZ_GKR_VARIANT=$(VARIANT) bench.cu gkr.cu ligerito.cu -o $@

clean:
	rm -rf build
