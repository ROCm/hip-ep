# ============================================================
# custom_kernels MatMulNBits bits=8 (uint8) Test, fp32 activations
#
#   make test        HIP_SDK=<sdk> [OFFLOAD=--offload-arch=<gfx>] [COVERAGE=1|2|3]
#   make test_custom OFFLOAD=... HIP_SDK=... SIZE=128x2880x5120 GS=128
#   make clean
#
# OFFLOAD defaults to the release target, gfx11-generic, and the kernels
# build at -O2 like custom_kernels_<arch>.dll, so the test runs the code
# that ships. Pass OFFLOAD=--offload-arch=gfx1151 (etc.) for a chip build.
#
# MODE=lookup (default) -- resolves the config from
# AUTOTUNE_DIR/lut/<LUT_ARCH>.fb (see LUT_ARCH below), falling back to
# autotune when that chip has no table (warned, never a hard
# failure). MODE=autotune always sweeps. lookup needs flatc + its include/ (a
# build tool, not part
# of this repo -- see README): FLATC=<path to flatc(.exe)> FLATBUFFERS_INC=<its
# include dir>.
#
# `test` runs the exe's own built-in `sweep` namespace: every categorical
# situation (group_size x zero-points) x a small typical-shape list,
# self-sampled to COVERAGE (default 3; see unit_test/README.md "Shape
# coverage"). Everything (inputs + CPU reference) is generated in-process --
# no python, no data files.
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
RANK     ?= 0
ifeq ($(RANK),1)
    override MODE := autotune
endif
COVERAGE ?= 3

ifeq ($(HIP_SDK),)
    $(error pass HIP_SDK=<HIP SDK root>)
endif

# Named UT preset; numeric sampling belongs to common/hip_adaptive_timing.h.
TIMING ?= standard

# ---- Paths ----

HIPCC        := $(HIP_SDK)/bin/hipcc.exe
INCLUDE_DIR  := ../../../include
KERNEL_HIP   := ../../../hip/matmul_nbits_kernel.hip
AUTOTUNE_DIR := ../../../hip/autotune/matmul_nbits

BUILD_DIR ?= out
TARGET_DIRECT := $(BUILD_DIR)/test_direct.exe
RESULTS_CSV   := $(BUILD_DIR)/results.csv

ARCH := $(patsubst --offload-arch=%,%,$(OFFLOAD))

# The tables are per chip, the build is per target: a gfx*-generic ARCH runs on
# every member chip, so it takes the table of the GPU the test runs on -- this
# machine's (amdgpu-arch) unless LUT_ARCH=gfxNNNN names another, e.g. for an exe
# that is copied to a different box. A concrete ARCH uses its own table.
ifeq ($(origin LUT_ARCH),undefined)
    ifneq ($(findstring generic,$(ARCH)),)
        LUT_ARCH := $(firstword $(shell "$(HIP_SDK)/bin/amdgpu-arch.exe"))
    else
        LUT_ARCH := $(ARCH)
    endif
endif
LUT_FB := $(AUTOTUNE_DIR)/lut/$(LUT_ARCH).fb

# MODE resolution: auto picks lut iff the arch's .fb exists; an explicit
# MODE=lookup with no .fb falls back to autotune (never a hard failure -- see
# mode_info below, which prints the fallback so it isn't silent).
#
# MODE=lookup links the real resolver so the bits=8 lookup this op issues is
# answered by the table itself: a table holding only other weight widths
# reports a miss and the kernel sweeps, which is the path this leaf covers.
ifeq ($(MODE),lookup)
    MODE_RESOLVED := $(if $(wildcard $(LUT_FB)),lookup,autotune)
else
    MODE_RESOLVED := autotune
endif

# The kernel picks its own source from this; MODE only decides whether the
# real resolver and table are linked, so both must agree or a run labelled
# autotune would still be resolving from a table.
KERNEL_MODE := $(if $(filter lookup,$(MODE_RESOLVED)),lookup,online)

FLATC ?= flatc
FLATBUFFERS_INC ?=

# ---- Build settings ----

# Match the MatMulNBits source options in the production CMake build.
KERNEL_FLAGS := -O2 -std=c++17 -x hip -ffp-contract=fast \
    -mllvm -structurizecfg-skip-uniform-regions=false
CXXFLAGS     := -O3 -std=c++17 -Wno-c23-extensions
INCLUDES     := -I$(INCLUDE_DIR)

# Standalone ranking controls compile the production source verbatim through
# a UT-only host adapter. Ordinary builds and production DLLs are unchanged.
ifeq ($(RANK),1)
    KERNEL_MODE := lookup
    KERNEL_HIP := ../../common/matmul_nbits_rank_adapter.hip
    INCLUDES += -DHIPDNN_UT_RANK_NBITS_ADAPTER=1
endif
ifneq ($(ADLX_INCLUDE),)
    INCLUDES += -I$(ADLX_INCLUDE)
endif

# ---- Test parameters (test_custom) ----

SIZE     ?= 128x2880x5120
GS       ?= 128
NO_ZEROS ?=

ifeq ($(NO_ZEROS),1)
    CXX_NZ_FLAG := --no-zeros
else
    CXX_NZ_FLAG :=
endif

# ---- OS-specific: run command + clean ----

ifeq ($(DETECTED_OS),Windows)
    HIP_SDK_WIN := $(subst /,\,$(HIP_SDK))
    RUN_CMD     = set "PATH=$(HIP_SDK_WIN)\bin;%PATH%" && set "HIPDNN_UT_TIMING=$(TIMING)" && set "HIPDNN_MATMUL_AUTOTUNE_MODE=$(KERNEL_MODE)" && set "HIPDNN_RESULTS_CSV=$(subst /,\,$(RESULTS_CSV))" && set "HIPDNN_RESULTS_OP=matmul_nbits" && set "HIPDNN_RESULTS_LEAF=Xfp32_Wi8_Yfp32" && set "HIPDNN_RESULTS_ARCH=$(ARCH)" && set "HIPDNN_RESULTS_MODE=$(MODE_RESOLVED)" && $(subst /,\,.\$(1))
    define DO_CLEAN
	if exist $(BUILD_DIR) rmdir /s /q $(BUILD_DIR)
    endef
else
    HIP_SDK_WIN := $(shell wslpath -w "$(HIP_SDK)")
    RUN_CMD     = cmd.exe /c "set PATH=$(HIP_SDK_WIN)\bin;%PATH% && set HIPDNN_UT_TIMING=$(TIMING) && set HIPDNN_MATMUL_AUTOTUNE_MODE=$(KERNEL_MODE) && set HIPDNN_RESULTS_CSV=$(RESULTS_CSV) && set HIPDNN_RESULTS_OP=matmul_nbits && set HIPDNN_RESULTS_LEAF=Xfp32_Wi8_Yfp32 && set HIPDNN_RESULTS_ARCH=$(ARCH) && set HIPDNN_RESULTS_MODE=$(MODE_RESOLVED) && %CD%\$(1)"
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

GEN_DIR := $(BUILD_DIR)/gen

$(GEN_DIR): | $(BUILD_DIR)
	@if not exist $(subst /,\,$(GEN_DIR)) mkdir $(subst /,\,$(GEN_DIR))

DIRECT_TEST_OBJ   := $(BUILD_DIR)/direct_test.obj
DIRECT_KERNEL_OBJ := $(BUILD_DIR)/direct_kernel.obj

# ---- MODE=lookup extras: flatc-generated header (kept, not python) + the real
# resolver, reused unmodified from hip/autotune/matmul_nbits/. The LUT bytes
# themselves are embedded directly into test_matmul_nbits_i8.cpp via a one-line
# C23 #embed (see the HIPDNN_LUT_LINKED_EXTERNALLY block there) --
# LUT_FB_HEADER just gives that #embed a path macro without needing python or
# a generated .cpp; it's a single #define line written by `echo`, not data.

LUT_GENERATED_H := $(GEN_DIR)/matmul_nbits_autotune_generated.h
LUT_FB_HEADER   := $(GEN_DIR)/lut_fb_path.h
AUTOTUNE_OBJ    := $(BUILD_DIR)/autotune.obj

$(LUT_GENERATED_H): $(AUTOTUNE_DIR)/matmul_nbits_autotune.fbs | $(GEN_DIR)
	$(FLATC) --cpp --gen-object-api --scoped-enums -o $(GEN_DIR) $(AUTOTUNE_DIR)/matmul_nbits_autotune.fbs

$(LUT_FB_HEADER): | $(GEN_DIR)
	@echo #define HIPDNN_LUT_FB "$(LUT_FB)" > $(subst /,\,$(LUT_FB_HEADER))

$(AUTOTUNE_OBJ): $(AUTOTUNE_DIR)/matmul_nbits_autotune.cpp $(AUTOTUNE_DIR)/matmul_nbits_lut_format.h $(LUT_GENERATED_H) | $(BUILD_DIR)
	$(HIPCC) -c $(CXXFLAGS) $(OFFLOAD) -x hip -I$(AUTOTUNE_DIR) -I$(GEN_DIR) -I$(FLATBUFFERS_INC) $(AUTOTUNE_DIR)/matmul_nbits_autotune.cpp -o $(AUTOTUNE_OBJ)

ifeq ($(MODE_RESOLVED),lookup)
    TEST_DEFINES       := -DHIPDNN_LUT_LINKED_EXTERNALLY=1
    LUT_EXTRA_INCLUDES := -I$(GEN_DIR) -I$(FLATBUFFERS_INC)
    LUT_OBJS           := $(AUTOTUNE_OBJ)
    LUT_HEADER_DEP     := $(LUT_FB_HEADER)
else
    TEST_DEFINES       :=
    LUT_EXTRA_INCLUDES :=
    LUT_OBJS           :=
    LUT_HEADER_DEP      :=
endif

# Optional object reuse for standalone rank builds. The caller must bind the
# object to the same production TU, headers, ISA and KERNEL_FLAGS in its build
# evidence. Normal builds always compile their own kernel.
RANK_KERNEL_OBJ ?=
ifneq ($(RANK_KERNEL_OBJ),)
    ifneq ($(RANK),1)
        $(error RANK_KERNEL_OBJ requires RANK=1)
    endif
    DIRECT_KERNEL_OBJ := $(RANK_KERNEL_OBJ)
    ifeq ($(wildcard $(RANK_KERNEL_OBJ)),)
        $(error RANK_KERNEL_OBJ must name an existing matching object)
    endif
endif

direct: FORCE mode_info $(LUT_OBJS) $(LUT_HEADER_DEP) | $(BUILD_DIR)
	$(HIPCC) -c $(CXXFLAGS) $(OFFLOAD) $(TEST_DEFINES) $(INCLUDES) -I$(AUTOTUNE_DIR) $(LUT_EXTRA_INCLUDES) -x hip test_matmul_nbits_i8.cpp -o $(DIRECT_TEST_OBJ)
ifeq ($(RANK_KERNEL_OBJ),)
	$(HIPCC) -c $(KERNEL_FLAGS) $(OFFLOAD) $(INCLUDES) $(KERNEL_HIP) -o $(DIRECT_KERNEL_OBJ)
endif
	$(HIPCC) $(OFFLOAD) $(DIRECT_TEST_OBJ) $(DIRECT_KERNEL_OBJ) $(LUT_OBJS) -o $(TARGET_DIRECT)

mode_info:
	@echo [MODE=$(MODE) -^> $(MODE_RESOLVED)] arch=$(ARCH) lut_fb=$(LUT_FB)
ifeq ($(MODE),lookup)
ifneq ($(MODE_RESOLVED),lookup)
	@echo [MODE=lookup] no LUT for $(LUT_ARCH) at $(LUT_FB) -- falling back to MODE=autotune
ifeq ($(LUT_ARCH),)
	@echo [MODE=lookup] no GPU detected for the $(ARCH) table; pass LUT_ARCH=gfxNNNN
endif
endif
endif
ifeq ($(MODE_RESOLVED),lookup)
ifeq ($(FLATBUFFERS_INC),)
	@echo ERROR: MODE=lookup needs FLATBUFFERS_INC=^<flatbuffers include dir^> (flatc's include/, a build tool outside the repo -- see README) 1>&2
	@exit /b 1
endif
endif

asm: | $(BUILD_DIR)
	$(HIPCC) -c $(KERNEL_FLAGS) --save-temps $(OFFLOAD) $(INCLUDES) $(KERNEL_HIP) -o $(BUILD_DIR)/matmul_nbits_kernel_asm.obj
	@echo "[asm] ISA saved -- look for .s files in $(BUILD_DIR)/"

# ============================================================
# Run / test targets (uniform API)
# ============================================================

clean:
	$(DO_CLEAN)

# make test = build + run the categorical x typical-shape sweep at
# $(COVERAGE) (default 3). No data files -- everything is in-process.
test: direct
	@$(RESET_RESULTS_CSV)
	$(call RUN_CMD,$(TARGET_DIRECT)) --coverage $(COVERAGE)

# One shape from Make variables / CLI (SIZE=, GS=, NO_ZEROS=1).
test_custom: direct
ifeq ($(CSV_FRESH),1)
	@$(RESET_RESULTS_CSV)
endif
	$(call RUN_CMD,$(TARGET_DIRECT)) $(SIZE) --group-size $(GS) $(CXX_NZ_FLAG)

# Build only. The unit_test/ aggregator passes PKG_DIR and PKG_NAME to collect the
# exe into its hipdnn-kernel-ut package layout.
build: direct
ifneq ($(PKG_DIR),)
ifeq ($(DETECTED_OS),Windows)
	@copy /Y $(subst /,\,$(TARGET_DIRECT)) "$(subst /,\,$(PKG_DIR))\$(PKG_NAME)" >nul
else
	@cp $(TARGET_DIRECT) $(PKG_DIR)/$(PKG_NAME)
endif
endif

FORCE:

.PHONY: test test_custom clean build direct asm mode_info FORCE
