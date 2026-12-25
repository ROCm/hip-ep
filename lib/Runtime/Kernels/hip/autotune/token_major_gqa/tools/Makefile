# ============================================================
# hip_token_major_gqa autotune sweep
#
# Host program that links the custom_kernels_<arch> library the table is
# for and times every kernel config of each shape through
# hip_token_major_gqa_configured, so it measures the kernels the product
# runs, built the way the product builds them.
#
#   make KERNELS_LIB=<build>/lib/Runtime/Kernels/libcustom_kernels_gfx1151.so
#   make run                     # built-in grid -> $(BEST_CSV), $(ALL_CSV)
#   make run SHAPES=shapes.csv   # batch,num_heads,kv_num_heads,head_dim,seq_q,seq_kv
#
# Then ../scripts/update_lut.py build/compile.
# ============================================================

HIP_SDK     ?= /opt/rocm
HIPCC       ?= $(HIP_SDK)/bin/hipcc
KERNELS_LIB ?= libcustom_kernels_gfx1151.so
BUILD_DIR   ?= build
TARGET_MS   ?= 20
SHAPES      ?=
BEST_CSV    ?= $(BUILD_DIR)/token_major_gqa_best.csv
ALL_CSV     ?= $(BUILD_DIR)/token_major_gqa_all.csv

KERNELS_DIR := $(dir $(abspath $(KERNELS_LIB)))
INCLUDES    := -I../../../../include -I../../../../../../../include -I..
TARGET      := $(BUILD_DIR)/token_major_gqa_autotune_sweep

ifneq ($(SHAPES),)
    SHAPES_ARG := --shapes $(SHAPES)
endif

all: $(TARGET)

$(TARGET): token_major_gqa_autotune_sweep.cpp
	@mkdir -p $(BUILD_DIR)
	$(HIPCC) -O2 -std=c++17 $(INCLUDES) $< -o $@ \
	    -L$(KERNELS_DIR) -l:$(notdir $(KERNELS_LIB)) \
	    -Wl,-rpath,$(KERNELS_DIR)

run: $(TARGET)
	$(TARGET) --best-csv $(BEST_CSV) --csv $(ALL_CSV) \
	    --target-ms $(TARGET_MS) $(SHAPES_ARG)

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all run clean
