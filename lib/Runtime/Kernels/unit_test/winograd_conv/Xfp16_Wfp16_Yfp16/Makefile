# ============================================================
# custom_kernels Winograd F(2x2, 3x3) conv (fp16 input, filter and output) Test
#
#   make test        HIP_SDK=<sdk> [OFFLOAD=--offload-arch=gfx11-generic] [COVERAGE=1|2|3] [TIMING=standard]
#   make test_custom HIP_SDK=<sdk> ARGS="--n 1 --c 64 --h 64 --w 64 --k 64 [--bias 0|1]
#                    [--act none|relu|leaky] [--alpha A] [--residual 0|1] [--scale S]
#                    [--post-act none|relu|leaky] [--post-alpha A] [--waves 0|4|8]
#                    [--shape-class 0|1]"
#   make clean
#
# The op has no autotune table and no tuner, so MODE is accepted for the
# uniform API but only labels out/results.csv.
#
# `test` runs every fused epilogue with 4 and 8 waves on the shapes COVERAGE
# selects (default 3; see unit_test/README.md "Shape coverage"), plus the
# value-range, -inf bias and argument-contract cases. Inputs and the CPU
# reference are generated in-process -- no python, no data files.
#
# The Winograd instances exist for gfx1151 (and gfx1170-gfx1172, gfx12): as in
# the production build, a gfx1151 or gfx11-generic OFFLOAD compiles the instance
# units for gfx1151 alone, a gfx1170-gfx1172, gfx11-7-generic or gfx12 OFFLOAD
# for its own arch, and any other OFFLOAD builds the entry point without
# instances. The test prints SKIP on a GPU without instances.
# ============================================================

ifeq ($(OS),Windows_NT)
    DETECTED_OS := Windows
    SHELL := cmd.exe
    .SHELLFLAGS := /c
else
    DETECTED_OS := WSL
endif

# ---- Required from CI / CLI ----

OFFLOAD  ?= --offload-arch=gfx11-generic
HIP_SDK  ?= $(HIP_PATH)
MODE     ?= lookup
COVERAGE ?= 3
TIMING ?= standard
ARGS     ?=

ifeq ($(HIP_SDK),)
    $(error pass HIP_SDK=<HIP SDK root>)
endif

# ---- Paths ----

HIPCC       := $(HIP_SDK)/bin/hipcc.exe
INCLUDE_DIR := ../../../include
KERNEL_DIR  := ../../../hip

BUILD_DIR ?= out
TARGET_DIRECT := $(BUILD_DIR)/test_direct.exe
RESULTS_CSV   := $(BUILD_DIR)/results.csv

ARCH := $(patsubst --offload-arch=%,%,$(OFFLOAD))

# ---- Build settings ----

KERNEL_FLAGS := -O3 -std=c++17 -x hip

# The instance units, as lib/Runtime/Kernels/CMakeLists.txt builds them.
ifneq ($(filter gfx1151 gfx11-generic,$(ARCH)),)
    WINOGRAD_OFFLOAD   := --offload-arch=gfx1151
    WINOGRAD_DEFINES   := -DHIP_WINOGRAD_DEVICE_ENABLED=1 -DHIP_WINOGRAD_DEVICE_GFX11=1
    ENTRY_DEFINES      :=
    WINOGRAD_INSTANCES := nw4 nw8
else ifneq ($(filter gfx1170 gfx1171 gfx1172 gfx11-7-generic gfx12-generic gfx1200 gfx1201,$(ARCH)),)
    WINOGRAD_OFFLOAD   := $(OFFLOAD)
    WINOGRAD_DEFINES   := -DHIP_WINOGRAD_DEVICE_ENABLED=1 -DHIP_WINOGRAD_DEVICE_GFX11=0
    ENTRY_DEFINES      :=
    WINOGRAD_INSTANCES := nw4 nw8
else
    WINOGRAD_OFFLOAD   := $(OFFLOAD)
    WINOGRAD_DEFINES   :=
    ENTRY_DEFINES      := -DHIP_WINOGRAD_NO_INSTANCES=1
    WINOGRAD_INSTANCES :=
endif
CXXFLAGS     := -O3 -std=c++17
INCLUDES     := -I$(INCLUDE_DIR)

# ---- OS-specific: run command + clean ----

ifeq ($(DETECTED_OS),Windows)
    HIP_SDK_WIN := $(subst /,\,$(HIP_SDK))
    RUN_CMD     = set "PATH=$(HIP_SDK_WIN)\bin;%PATH%" && set "HIPDNN_RESULTS_CSV=$(subst /,\,$(RESULTS_CSV))" && set "HIPDNN_RESULTS_OP=winograd_conv" && set "HIPDNN_RESULTS_LEAF=Xfp16_Wfp16_Yfp16" && set "HIPDNN_RESULTS_ARCH=$(ARCH)" && set "HIPDNN_RESULTS_MODE=$(MODE)" && set "HIPDNN_UT_TIMING=$(TIMING)" && $(subst /,\,.\$(1))
    define DO_CLEAN
	if exist $(BUILD_DIR) rmdir /s /q $(BUILD_DIR)
    endef
else
    HIP_SDK_WIN := $(shell wslpath -w "$(HIP_SDK)")
    RUN_CMD     = cmd.exe /c "set PATH=$(HIP_SDK_WIN)\bin;%PATH% && set HIPDNN_RESULTS_CSV=$(RESULTS_CSV) && set HIPDNN_RESULTS_OP=winograd_conv && set HIPDNN_RESULTS_LEAF=Xfp16_Wfp16_Yfp16 && set HIPDNN_RESULTS_ARCH=$(ARCH) && set HIPDNN_RESULTS_MODE=$(MODE) && set HIPDNN_UT_TIMING=$(TIMING) && %CD%\$(1)"
    define DO_CLEAN
	rm -rf $(BUILD_DIR)
    endef
endif

CSV_FRESH ?= 1
RESET_RESULTS_CSV = if exist $(subst /,\,$(RESULTS_CSV)) del $(subst /,\,$(RESULTS_CSV))

# ============================================================
# Build
# ============================================================

ifeq ($(DETECTED_OS),Windows)
$(BUILD_DIR):
	@if not exist $(BUILD_DIR) mkdir $(BUILD_DIR)
else
$(BUILD_DIR):
	@mkdir -p $@
endif

DIRECT_TEST_OBJ     := $(BUILD_DIR)/direct_test.obj
DIRECT_WEIGHT_OBJ   := $(BUILD_DIR)/direct_weight.obj
DIRECT_ENTRY_OBJ    := $(BUILD_DIR)/direct_entry.obj
DIRECT_INSTANCE_OBJ := $(foreach nw,$(WINOGRAD_INSTANCES),$(BUILD_DIR)/direct_$(nw).obj)
INSTANCE_COMPILE    := $(HIPCC) -c $(KERNEL_FLAGS) $(WINOGRAD_OFFLOAD) $(WINOGRAD_DEFINES) $(INCLUDES)

direct: FORCE | $(BUILD_DIR)
	$(HIPCC) -c $(CXXFLAGS) $(OFFLOAD) $(INCLUDES) -x hip test_winograd_conv.cpp -o $(DIRECT_TEST_OBJ)
	$(HIPCC) -c $(KERNEL_FLAGS) $(OFFLOAD) $(INCLUDES) $(KERNEL_DIR)/winograd_weight_kernel.hip -o $(DIRECT_WEIGHT_OBJ)
	$(HIPCC) -c $(KERNEL_FLAGS) $(OFFLOAD) $(ENTRY_DEFINES) $(INCLUDES) $(KERNEL_DIR)/winograd/winograd_conv_kernel.hip -o $(DIRECT_ENTRY_OBJ)
ifneq ($(WINOGRAD_INSTANCES),)
	$(INSTANCE_COMPILE) $(KERNEL_DIR)/winograd/winograd_conv_nw4.hip -o $(BUILD_DIR)/direct_nw4.obj
	$(INSTANCE_COMPILE) $(KERNEL_DIR)/winograd/winograd_conv_nw8.hip -o $(BUILD_DIR)/direct_nw8.obj
endif
	$(HIPCC) $(OFFLOAD) $(DIRECT_TEST_OBJ) $(DIRECT_WEIGHT_OBJ) $(DIRECT_ENTRY_OBJ) $(DIRECT_INSTANCE_OBJ) -o $(TARGET_DIRECT)

# ============================================================
# Run / test targets (uniform API)
# ============================================================

clean:
	$(DO_CLEAN)

# make test = build + run every epilogue and wave configuration at $(COVERAGE)
# (default 3). No data files -- everything is in-process.
test: direct
	@$(RESET_RESULTS_CSV)
	$(call RUN_CMD,$(TARGET_DIRECT)) --coverage $(COVERAGE)

# One explicit case through ARGS= (the exe's --n --c --h --w --k and the
# optional epilogue and configuration flags), checked and timed like the suite.
test_custom: direct
	$(if $(strip $(ARGS)),,$(error test_custom requires one explicit case in ARGS))
ifeq ($(CSV_FRESH),1)
	@$(RESET_RESULTS_CSV)
endif
	$(call RUN_CMD,$(TARGET_DIRECT)) $(ARGS)

# Build only. The unit_test/ aggregator passes PKG_DIR and PKG_NAME to collect
# the exe into its hipdnn-kernel-ut package layout.
build: direct
ifneq ($(PKG_DIR),)
ifeq ($(DETECTED_OS),Windows)
	@copy /Y $(subst /,\,$(TARGET_DIRECT)) "$(subst /,\,$(PKG_DIR))\$(PKG_NAME)" >nul
else
	@cp $(TARGET_DIRECT) $(PKG_DIR)/$(PKG_NAME)
endif
endif

FORCE:

.PHONY: test test_custom clean build direct FORCE
