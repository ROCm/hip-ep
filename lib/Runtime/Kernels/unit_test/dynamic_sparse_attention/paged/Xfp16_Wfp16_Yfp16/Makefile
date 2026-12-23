# Native FP16 SparsePagedAttention: selected KV, paged append, attention/reduce.
# test_custom: B H G D P S M QLENS PAST MAX_SELECTED COUNTS COUNT_PATTERN
# INDICES MAP ALIAS SCALE SEED CONFIG SYNC_DIAGNOSTIC ERROR.
# RANK=1 uses the shared native ranker and a private empty registry.
ifeq ($(OS),Windows_NT)
SHELL := cmd.exe
.SHELLFLAGS := /c
HIPCC = $(HIP_SDK)/bin/hipcc.exe
else
HIPCC = $(HIP_SDK)/bin/hipcc
endif
HIP_SDK ?= $(HIP_PATH)
OFFLOAD ?= --offload-arch=gfx11-generic
ARCH := $(patsubst --offload-arch=%,%,$(OFFLOAD))
ifeq ($(origin LUT_ARCH),undefined)
ifneq ($(findstring generic,$(ARCH)),)
ifeq ($(OS),Windows_NT)
LUT_ARCH := $(firstword $(shell "$(HIP_SDK)/bin/amdgpu-arch.exe" 2>NUL))
else
LUT_ARCH := $(firstword $(shell "$(HIP_SDK)/bin/amdgpu-arch" 2>/dev/null))
endif
else
LUT_ARCH := $(ARCH)
endif
endif
MODE ?= lookup
RANK ?= 0
COVERAGE ?= 3
TIMING ?= standard
BUILD_DIR ?= out
FLATC ?= flatc
FLATBUFFERS_INC ?=
BASELINE_SOURCE ?=
B ?= 1
H ?= 16
G ?= 2
D ?= 256
P ?= 0
S ?= 256
M ?= 0
QLENS ?= 1
PAST ?= 8191
MAX_SELECTED ?= 2048
COUNTS ?=
COUNT_PATTERN ?= full
INDICES ?= random
MAP ?= permuted
ALIAS ?= 1
SCALE ?= 0.0625
SEED ?= 1223
CONFIG ?=
SYNC_DIAGNOSTIC ?= off
ERROR ?= none
RESULTS_CSV ?= $(BUILD_DIR)/results.csv
CSV_FRESH ?= 1
INCLUDE_DIR := ../../../../include
AUTOTUNE_DIR := ../../../../hip/autotune/sparse_paged_attention
LUT_FB ?= $(AUTOTUNE_DIR)/lut/$(LUT_ARCH).fb
LUT_FB_CPP = $(subst \,/,$(LUT_FB))
KERNEL_HIP := ../../../../hip/dynamic_sparse_attention_kernel.hip
COMMON_HEADERS := $(wildcard ../../../common/*.h)
PUBLIC_HEADERS := $(wildcard $(INCLUDE_DIR)/*.h)
AUTOTUNE_HEADERS := $(wildcard $(AUTOTUNE_DIR)/*.h)
CXXFLAGS := -O3 -std=c++17 -x hip -Wno-deprecated-declarations -Wno-c23-extensions
KERNEL_FLAGS := -O2 -std=c++17 -x hip -ffp-contract=fast -Wno-deprecated-declarations
INCLUDES := -I../../../../hip -I$(INCLUDE_DIR) -I$(AUTOTUNE_DIR) -I../../../../hip/autotune/gqa -I$(BUILD_DIR)/generated -I$(FLATBUFFERS_INC)
TEST_DEFINES :=
LUT_DEP :=
ifeq ($(RANK),1)
override MODE := autotune
KERNEL_HIP := ../../../common/sparse_paged_attention_rank_adapter.hip
TEST_DEFINES += -DHIPDNN_UT_RANK_SPARSE_ADAPTER=1
else
ifneq ($(wildcard $(LUT_FB)),)
TEST_DEFINES += -DHIPDNN_SPARSE_PAGED_LUT_EMBED=1
LUT_DEP := $(LUT_FB) $(BUILD_DIR)/generated/lut_fb_path.h
else
ifneq ($(origin LUT_FB),file)
$(error explicit LUT_FB file does not exist)
endif
endif
endif
ifneq ($(BASELINE_SOURCE),)
ifneq ($(RANK),0)
$(error BASELINE_SOURCE requires RANK=0)
endif
KERNEL_HIP := $(BASELINE_SOURCE)
TEST_DEFINES += -DHIPDNN_SPARSE_PAGED_BASELINE=1
endif
ifneq ($(ADLX_INCLUDE),)
CXXFLAGS += -I$(ADLX_INCLUDE)
endif
ifeq ($(HIP_SDK),)
$(error pass HIP_SDK)
endif
ifeq ($(FLATBUFFERS_INC),)
$(error pass FLATBUFFERS_INC matching FLATC)
endif
ifneq ($(filter $(MODE),lookup autotune),$(MODE))
$(error MODE must be lookup or autotune)
endif
GEN := $(BUILD_DIR)/generated/sparse_paged_attention_autotune_generated.h
TEST_OBJ := $(BUILD_DIR)/test.obj
KERNEL_OBJ := $(BUILD_DIR)/kernel.obj
RESOLVER_OBJ := $(BUILD_DIR)/autotune.obj
TARGET := $(BUILD_DIR)/test_dynamic_sparse_attention.exe
.DEFAULT_GOAL := test
$(BUILD_DIR)/generated:
ifeq ($(OS),Windows_NT)
	@if not exist "$(subst /,\,$@)" mkdir "$(subst /,\,$@)"
else
	mkdir -p "$@"
endif
$(GEN): $(AUTOTUNE_DIR)/sparse_paged_attention_autotune.fbs | $(BUILD_DIR)/generated
	"$(FLATC)" --cpp --gen-object-api --scoped-enums -o "$(BUILD_DIR)/generated" $<
$(BUILD_DIR)/generated/lut_fb_path.h: FORCE | $(BUILD_DIR)/generated
ifeq ($(OS),Windows_NT)
	@echo #define HIPDNN_SPARSE_PAGED_LUT_FB "$(LUT_FB_CPP)" > "$(BUILD_DIR)/generated/lut_fb_path.h"
else
	@printf '%s\\n' '#define HIPDNN_SPARSE_PAGED_LUT_FB "$(LUT_FB_CPP)"' > "$@"
endif
$(TEST_OBJ): test_dynamic_sparse_attention.cpp $(COMMON_HEADERS) $(PUBLIC_HEADERS) $(AUTOTUNE_HEADERS) $(LUT_DEP) | $(BUILD_DIR)/generated
	"$(HIPCC)" -c $(CXXFLAGS) $(OFFLOAD) $(TEST_DEFINES) $(INCLUDES) $< -o $@
$(KERNEL_OBJ): $(KERNEL_HIP) ../../../../hip/dynamic_sparse_attention_kernel.hip $(PUBLIC_HEADERS) $(AUTOTUNE_HEADERS) | $(BUILD_DIR)/generated
	"$(HIPCC)" -c $(KERNEL_FLAGS) $(OFFLOAD) $(INCLUDES) $< -o $@
$(RESOLVER_OBJ): $(AUTOTUNE_DIR)/sparse_paged_attention_autotune.cpp $(GEN) $(PUBLIC_HEADERS) $(AUTOTUNE_HEADERS) | $(BUILD_DIR)/generated
	"$(HIPCC)" -c $(CXXFLAGS) $(OFFLOAD) $(INCLUDES) $< -o $@
$(TARGET): $(TEST_OBJ) $(KERNEL_OBJ) $(RESOLVER_OBJ)
	"$(HIPCC)" $(OFFLOAD) $^ -o $@
KERNEL_MODE := $(if $(filter autotune,$(MODE)),online,lookup)
ifeq ($(OS),Windows_NT)
RUN = set "PATH=$(subst /,\,$(HIP_SDK))\bin;%PATH%" && set "HIPDNN_SPARSE_PAGED_ATTENTION_AUTOTUNE_MODE=$(KERNEL_MODE)" && set "HIPDNN_UT_TIMING=$(TIMING)" && set "HIPDNN_RESULTS_CSV=$(subst /,\,$(RESULTS_CSV))" && set "HIPDNN_RESULTS_ARCH=$(LUT_ARCH)" && set "HIPDNN_RESULTS_MODE=$(MODE)" && "$(subst /,\,$(TARGET))"
else
RUN = HIPDNN_SPARSE_PAGED_ATTENTION_AUTOTUNE_MODE=$(KERNEL_MODE) HIPDNN_UT_TIMING=$(TIMING) HIPDNN_RESULTS_CSV="$(RESULTS_CSV)" HIPDNN_RESULTS_ARCH=$(LUT_ARCH) HIPDNN_RESULTS_MODE=$(MODE) "$(TARGET)"
endif
test: $(TARGET)
ifeq ($(CSV_FRESH),1)
ifeq ($(OS),Windows_NT)
	@if exist "$(subst /,\,$(RESULTS_CSV))" del "$(subst /,\,$(RESULTS_CSV))"
else
	rm -f "$(RESULTS_CSV)"
endif
endif
	$(RUN) --coverage $(COVERAGE)
test_custom: $(TARGET)
	$(RUN) --b $(B) --h $(H) --g $(G) --d $(D) --pages $(P) --page-size $(S) --table-columns $(M) --q-lens $(QLENS) --past $(PAST) --max-selected $(MAX_SELECTED) --count-pattern $(COUNT_PATTERN) --indices $(INDICES) --map $(MAP) --alias $(ALIAS) --scale $(SCALE) --seed $(SEED) --error $(ERROR) --sync-diagnostic $(SYNC_DIAGNOSTIC) $(if $(COUNTS),--counts $(COUNTS)) $(if $(CONFIG),--config "$(CONFIG)")
build: $(TARGET)
ifneq ($(PKG_DIR),)
ifeq ($(OS),Windows_NT)
	@copy /Y "$(subst /,\,$(TARGET))" "$(subst /,\,$(PKG_DIR))/$(PKG_NAME)" >nul
else
	cp "$(TARGET)" "$(PKG_DIR)/$(PKG_NAME)"
endif
endif
clean:
ifeq ($(OS),Windows_NT)
	@if exist "$(subst /,\,$(BUILD_DIR))" rmdir /s /q "$(subst /,\,$(BUILD_DIR))"
else
	rm -rf "$(BUILD_DIR)"
endif
FORCE:
.PHONY: test test_custom build clean FORCE
