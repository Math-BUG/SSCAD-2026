NVCC ?= nvcc
CUDA_ARCH ?=
BUILD_DIR ?= build
TARGET := $(BUILD_DIR)/cuml_based_dbscan

SOURCES := \
	src/main.cu \
	src/neighborhood.cu \
	src/neighborhood_tiled.cu \
	src/neighborhood_cublas.cu \
	src/core_points.cu \
	src/connected_components.cu \
	src/border_assignment.cu \
	src/packed_levels.cu \
	src/streaming_graph.cu \
	src/dbscan_multi.cu \
	src/dbscan_single.cu \
	src/dbscan_multi_eps.cu \
	src/dbscan_multi_minpts.cu \
	src/dbscan_multi_both.cu

NVCCFLAGS ?= -O3 -std=c++17 -lineinfo --expt-relaxed-constexpr
INCLUDES := -Iinclude
LDLIBS ?= -lcublas

ifneq ($(MAKECMDGOALS),clean)
ifeq ($(strip $(CUDA_ARCH)),)
$(error CUDA_ARCH is required, for example: make CUDA_ARCH=75)
endif
endif

GENCODE := \
	-gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH) \
	-gencode arch=compute_$(CUDA_ARCH),code=compute_$(CUDA_ARCH)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SOURCES) $(wildcard include/*.cuh)
	mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(GENCODE) $(INCLUDES) $(SOURCES) -o $(TARGET) $(LDLIBS)

clean:
	$(RM) $(TARGET)
