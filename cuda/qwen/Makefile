NVCC ?= nvcc
CXX ?= c++
CUDA_ARCH ?= sm_103
AKITA_DIR ?= ../akita
OUT := build/$(CUDA_ARCH)

.PHONY: all host-check
all: $(OUT)/round.o $(OUT)/shout.o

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

.PHONY: device-check
device-check: $(OUT)/round-device-check

$(OUT)/round-device-check: round-device-check.cu $(OUT)/round.o $(OUT)/shout.o
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(AKITA_DIR) $^ -o $@
