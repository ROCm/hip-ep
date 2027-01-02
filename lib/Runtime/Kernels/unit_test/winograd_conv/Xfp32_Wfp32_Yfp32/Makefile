# ============================================================
# custom_kernels Winograd F(2x2, 3x3) conv (fp32 input, filter and output) Test
#
#   make test        HIP_SDK=<sdk> [OFFLOAD=--offload-arch=gfx11-generic] [COVERAGE=1|2|3] [TIMING=standard]
#   make test_custom HIP_SDK=<sdk> ARGS="--c 64 --h 64 --w 64 --k 64 [--bias 0|1]
#                    [--act none|relu|leaky] [--alpha A] [--residual 0|1] [--scale S]
#                    [--post-act none|relu|leaky] [--post-alpha A] [--k-rows 0|32|64|80]"
#   make clean
#
# The op has no autotune table and no tuner, so MODE is accepted for the
# uniform API but only labels out/results.csv.
#
# `test` runs every fused epilogue with every block shape on the shapes
# COVERAGE selects (default 3; see unit_test/README.md "Shape coverage"), plus
# the bit-identity, non-finite and argument-contract cases. Inputs and the CPU
# reference are generated in-process -- no python, no data files.
#
# The instances exist for gfx115x, gfx117x and gfx120x: as in the production
# build, an OFFLOAD of one of these archs or of their generic target compiles
# them for itself, and any other OFFLOAD builds the entry point without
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

# The instance unit, as lib/Runtime/Kernels/CMakeLists.txt builds it.
ifneq ($(filter gfx1150 gfx1151 gfx1152 gfx1153 gfx11-generic gfx1170 gfx1171 gfx1172 gfx11-7-generic gfx1200 gfx1201 gfx12-generic,$(ARCH)),)
    ENTRY_DEFINES       :=
    DIRECT_INSTANCE_OBJ := $(BUILD_DIR)/direct_instances.obj
else
    ENTRY_DEFINES       := -DHIP_WINOGRAD_F32_NO_INSTANCES=1
    DIRECT_INSTANCE_OBJ :=
endif
CXXFLAGS     := -O3 -std=c++17
INCLUDES     := -I$(INCLUDE_DIR)

# ---- OS-specific: run command + clean ----

ifeq ($(DETECTED_OS),Windows)
    HIP_SDK_WIN := $(subst /,\,$(HIP_SDK))
    RUN_CMD     = set "PATH=$(HIP_SDK_WIN)\bin;%PATH%" && set "HIPDNN_RESULTS_CSV=$(subst /,\,$(RESULTS_CSV))" && set "HIPDNN_RESULTS_OP=winograd_conv" && set "HIPDNN_RESULTS_LEAF=Xfp32_Wfp32_Yfp32" && set "HIPDNN_RESULTS_ARCH=$(ARCH)" && set "HIPDNN_RESULTS_MODE=$(MODE)" && set "HIPDNN_UT_TIMING=$(TIMING)" && $(subst /,\,.\$(1))
    define DO_CLEAN
	if exist $(BUILD_DIR) rmdir /s /q $(BUILD_DIR)
    endef
else
    HIP_SDK_WIN := $(shell wslpath -w "$(HIP_SDK)")
    RUN_CMD     = cmd.exe /c "set PATH=$(HIP_SDK_WIN)\bin;%PATH% && set HIPDNN_RESULTS_CSV=$(RESULTS_CSV) && set HIPDNN_RESULTS_OP=winograd_conv && set HIPDNN_RESULTS_LEAF=Xfp32_Wfp32_Yfp32 && set HIPDNN_RESULTS_ARCH=$(ARCH) && set HIPDNN_RESULTS_MODE=$(MODE) && set HIPDNN_UT_TIMING=$(TIMING) && %CD%\$(1)"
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

DIRECT_TEST_OBJ  := $(BUILD_DIR)/direct_test.obj
DIRECT_ENTRY_OBJ := $(BUILD_DIR)/direct_entry.obj

direct: FORCE | $(BUILD_DIR)
	$(HIPCC) -c $(CXXFLAGS) $(OFFLOAD) $(INCLUDES) -x hip test_winograd_conv.cpp -o $(DIRECT_TEST_OBJ)
	$(HIPCC) -c $(KERNEL_FLAGS) $(OFFLOAD) $(ENTRY_DEFINES) $(INCLUDES) $(KERNEL_DIR)/winograd/winograd_conv_f32_kernel.hip -o $(DIRECT_ENTRY_OBJ)
ifneq ($(DIRECT_INSTANCE_OBJ),)
	$(HIPCC) -c $(KERNEL_FLAGS) $(OFFLOAD) $(INCLUDES) $(KERNEL_DIR)/winograd/winograd_conv_f32.hip -o $(DIRECT_INSTANCE_OBJ)
endif
	$(HIPCC) $(OFFLOAD) $(DIRECT_TEST_OBJ) $(DIRECT_ENTRY_OBJ) $(DIRECT_INSTANCE_OBJ) -o $(TARGET_DIRECT)

# ============================================================
# Run / test targets (uniform API)
# ============================================================

clean:
	$(DO_CLEAN)

# make test = build + run every epilogue and block shape at $(COVERAGE)
# (default 3). No data files -- everything is in-process.
test: direct
	@$(RESET_RESULTS_CSV)
	$(call RUN_CMD,$(TARGET_DIRECT)) --coverage $(COVERAGE)

# One explicit case through ARGS= (the exe's --c --h --w --k and the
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
