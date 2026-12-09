# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
# make test_custom HIP_SDK=<sdk> ROWS=257 OFFSET=1
HIP_SDK ?= $(HIP_PATH)
OFFLOAD ?= --offload-arch=gfx11-generic
TIMING ?= standard
COVERAGE ?= 3
MODE ?= lookup
ROWS ?= 257
OFFSET ?= 0
BUILD_DIR ?= out
CSV_FRESH ?= 1
ADLX_INCLUDE ?=

HIPCC := $(HIP_SDK)/bin/hipcc.exe
TARGET := $(BUILD_DIR)/test_rounded_rms_norm.exe
KERNEL := ../../../hip/rms_norm_kernel.hip
FLAGS := -x hip -O3 -std=c++17 -ffp-contract=fast $(OFFLOAD) -I../../../include
ifneq ($(ADLX_INCLUDE),)
FLAGS += -I"$(ADLX_INCLUDE)"
endif
ARCH := $(patsubst --offload-arch=%,%,$(OFFLOAD))
ifeq ($(OS),Windows_NT)
SHELL := cmd.exe
.SHELLFLAGS := /c
WIN_SDK := $(subst /,\,$(HIP_SDK))
MKDIR = if not exist "$(BUILD_DIR)" mkdir "$(BUILD_DIR)"
CLEAN = if exist "$(BUILD_DIR)" rmdir /s /q "$(BUILD_DIR)"
PACKAGE = copy /Y "$(subst /,\,$(TARGET))" "$(subst /,\,$(PKG_DIR))\$(PKG_NAME)" >nul
else
WIN_SDK := $(shell wslpath -w "$(HIP_SDK)")
MKDIR = mkdir -p "$(BUILD_DIR)"
CLEAN = rm -rf "$(BUILD_DIR)"
PACKAGE = cp "$(TARGET)" "$(PKG_DIR)/$(PKG_NAME)"
endif

CSV := $(subst /,\,$(BUILD_DIR)/results.csv)
ENV_CMD = set "PATH=$(WIN_SDK)\bin;%PATH%" && set "HIPDNN_UT_TIMING=$(TIMING)" && set "HIPDNN_RESULTS_CSV=$(CSV)" && set "HIPDNN_RESULTS_ARCH=$(ARCH)" && set "HIPDNN_RESULTS_MODE=$(MODE)"
RUN_CMD = $(ENV_CMD) && "$(subst /,\,$(TARGET))"
ifeq ($(OS),Windows_NT)
run = $(RUN_CMD) $(1)
fresh = if exist "$(CSV)" del "$(CSV)"
else
run = cmd.exe /c '$(RUN_CMD) $(1)'
fresh = rm -f "$(BUILD_DIR)/results.csv"
endif

.PHONY: build test test_custom clean
build:
	@$(MKDIR)
	"$(HIPCC)" $(FLAGS) test_rounded_rms_norm.cpp $(KERNEL) -o "$(TARGET)"
ifneq ($(PKG_DIR),)
	@$(PACKAGE)
endif

test: build
	@$(fresh)
	$(call run,--coverage $(COVERAGE))

test_custom: build
ifeq ($(CSV_FRESH),1)
	@$(fresh)
endif
	$(call run,--rows $(ROWS) --offset $(OFFSET))

clean:
	@$(CLEAN)
