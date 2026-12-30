# Kernel unit tests: build every leaf, then run them through hipdnn-kernel-ut.exe,
# the same controller the packaging CI runs.
#
#   make test  HIP_SDK=<sdk> [OFFLOAD=--offload-arch=<gfx>] [MODE=lookup|autotune] [COVERAGE=1|2|3] [TIMING=screen|standard|confirm]
#   make build OFFLOAD=... HIP_SDK=... HIP_EP_PACKAGE=...   (build only)
#   make clean OFFLOAD=... HIP_SDK=...
#
# `build` runs each leaf's own `make build` (the kernel sources are compiled into
# the leaf), collects the executables into out/bin/kernel-tests/<arch>/ under the
# names the CMake package installs, and builds out/bin/hipdnn-kernel-ut.exe from
# kernel_ut_main.cpp. `test` then runs, from out/bin,
#   hipdnn-kernel-ut.exe --mode <MODE> --coverage <COVERAGE>
# with the CI package's layout, exit codes and out/results.csv. Add -j to build
# the leaves in parallel. KV-Pareto links an existing HIP_EP_PACKAGE built
# with HIP_EP_ENABLE_KV_PARETO=ON, instead of compiling duplicate kernels.
#
# OFFLOAD defaults to the release target, gfx11-generic, as in every leaf; a
# generic build looks up the table of the GPU it runs on (LUT_ARCH, see a
# leaf Makefile).

ifeq ($(OS),Windows_NT)
    DETECTED_OS := Windows
    SHELL := cmd.exe
    .SHELLFLAGS := /c
else
    DETECTED_OS := WSL
endif

OFFLOAD  ?= --offload-arch=gfx11-generic
HIP_SDK  ?=
HIP_EP_PACKAGE ?=
MODE     ?= lookup
COVERAGE ?= 3
TIMING   ?= standard

ifeq ($(HIP_SDK),)
    $(error pass HIP_SDK=<HIP SDK root>)
endif

# Keep in sync with unit_test/CMakeLists.txt and kernel_ut_main.cpp.
LEAVES := cast/Xany_Yany_bf16 cast/Xfp32_Yfp64 \
	conv/Xfp16_Wfp16_Yfp16 \
	gemm/Xfp16_Wfp16_Yfp16 gemm/Xbf16_Wbf16_Ybf16 gemm/Xfp32_Wfp32_Yfp32 gemm/Xfp16_Wfp16_Yfp32 gemm/Xbf16_Wbf16_Yfp32 \
	div/Xbf16_Wbf16_Ybf16 \
	elementwise_binary/Xfp64_Wfp64_Yfp64 \
	gather_block_quantized/Xi64_Wfp8_Yfp16 \
	gather_block_quantized/Xi64_Wu4_Yfp16 gather_block_quantized/Xi64_Wu8_Yfp16 \
	gemv/Xfp16_Wfp16_Yfp16 gemv/Xfp32_Wfp32_Yfp32 \
	gqa/kv_pareto/Xfp16_Wi8_Yfp16 \
	gqa/decode/Xfp16_Wfp16_Yfp16 gqa/decode/Xfp16_Wi8_Yfp16 \
	gqa/prefill/Xfp16_Wfp16_Yfp16 gqa/prefill/Xfp16_Wi8_Yfp16 \
	matmul_nbits/Xfp16_Wu2_Yfp16 matmul_nbits/Xfp16_Wu3_Yfp16 \
	matmul_nbits/Xfp16_Wu4_Yfp16 matmul_nbits/Xfp16_Wi8_Yfp16 \
	matmul_nbits/Xfp32_Wu2_Yfp32 matmul_nbits/Xfp32_Wu3_Yfp32 \
	matmul_nbits/Xfp32_Wu4_Yfp32 matmul_nbits/Xfp32_Wi8_Yfp32 \
	dynamic_sparse_attention/paged/Xfp16_Wfp16_Yfp16 \
	paged_attention/decode/Xfp16_Wfp16_Yfp16 paged_attention/prefill/Xfp16_Wfp16_Yfp16 \
	paged_attention/decode/Xfp32_Wfp16_Yfp16_mrope paged_attention/prefill/Xfp32_Wfp16_Yfp16_mrope \
	qmoe/Xfp16_Wu4_Yfp16 \
	rope/Xfp16_Wfp16_Yfp16 \
	group_norm/Xfp16_Wfp16_Yfp16 group_norm/Xbf16_Wbf16_Ybf16 \
	group_norm/Xfp32_Wfp32_Yfp32 group_norm/Xfp64_Wfp64_Yfp64 \
	winograd_conv/Xfp16_Wfp16_Yfp16 \
	qmoe_ragged_mm/Xfp16_Wu4_Yfp16

ARCH  := $(patsubst --offload-arch=%,%,$(OFFLOAD))
HIPCC := $(HIP_SDK)/bin/hipcc.exe
PKG   := out/bin
KT    := $(PKG)/kernel-tests/$(ARCH)

# A leaf's packaged executable, named as in CMakeLists.txt / kernel_ut_main.cpp:
# matmul_nbits/Xfp16_Wu4_Yfp16 -> hipdnn-kernel-ut-matmul-nbits-xfp16-wu4-yfp16.exe
ut_exe = hipdnn-kernel-ut-$(subst _,-,$(subst /,-,$(subst X,x,$(subst W,w,$(subst Y,y,$(1)))))).exe

ifeq ($(DETECTED_OS),Windows)
    HIP_SDK_WIN := $(subst /,\,$(HIP_SDK))
    HIP_EP_PACKAGE_WIN := $(subst /,\,$(HIP_EP_PACKAGE))
    MKDIR_KT    = if not exist $(subst /,\,$(KT)) mkdir $(subst /,\,$(KT))
    RUN_UT      = cd $(subst /,\,$(PKG)) && set "PATH=$(HIP_EP_PACKAGE_WIN)\bin;$(HIP_SDK_WIN)\bin;%PATH%" && hipdnn-kernel-ut.exe $(1)
    RM_OUT      = if exist out rmdir /s /q out
else
    HIP_SDK_WIN := $(shell wslpath -w "$(HIP_SDK)")
    HIP_EP_PACKAGE_WIN := $(if $(HIP_EP_PACKAGE),$(shell wslpath -w "$(HIP_EP_PACKAGE)"),)
    MKDIR_KT    = mkdir -p $(KT)
    RUN_UT      = cd $(PKG) && cmd.exe /c "set PATH=$(HIP_EP_PACKAGE_WIN)\bin;$(HIP_SDK_WIN)\bin;%PATH% && hipdnn-kernel-ut.exe $(1)"
    RM_OUT      = rm -rf out
endif

CLEAN_LEAVES := $(addprefix clean/,$(LEAVES))

.PHONY: test build clean $(LEAVES) $(CLEAN_LEAVES)

test: build
	$(call RUN_UT,--mode $(MODE) --coverage $(COVERAGE) --timing $(TIMING))

build: $(LEAVES) $(PKG)/hipdnn-kernel-ut.exe

$(KT):
	@$(MKDIR_KT)

$(LEAVES): | $(KT)
	$(MAKE) -C $@ build OFFLOAD=$(OFFLOAD) HIP_SDK=$(HIP_SDK) MODE=$(MODE) PKG_DIR=$(abspath $(KT)) PKG_NAME=$(call ut_exe,$@)

$(PKG)/hipdnn-kernel-ut.exe: kernel_ut_main.cpp | $(KT)
	$(HIPCC) -O3 -std=c++17 -w $(OFFLOAD) -DHIP_EP_KV_PARETO_ENABLED=1 -x hip kernel_ut_main.cpp -o $@

clean: $(CLEAN_LEAVES)
	@$(RM_OUT)

$(CLEAN_LEAVES):
	$(MAKE) -C $(patsubst clean/%,%,$@) clean OFFLOAD=$(OFFLOAD) HIP_SDK=$(HIP_SDK)
