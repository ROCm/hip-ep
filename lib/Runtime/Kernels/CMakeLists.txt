##
# ** Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# Custom HIP kernels for ops without ROCm library support.
#
# This tree lives under lib/Runtime/ because the kernels are the
# GPU-architecture-dependent half of the runtime (the EP/compiler proper are
# arch-independent). The build artifacts intentionally keep the
# custom_kernels_<arch> name regardless of the directory: the EP's JIT
# arch-probing (LlvmIrJit) and the CI co-location checks key on that exact
# filename, so the output names are decoupled from the directory name -- do not
# rename the targets to match the folder.
#
# Per-arch shared libraries: one SHARED library per arch in HIP_ARCHITECTURES,
# each carrying a single fatbin slice. The EP DLL dlopens the matching variant
# at JIT init via gcnArchName probing. No static archive is produced; the EP
# DLL no longer carries hip_* launcher symbols.
#
# Build flow (per arch):
#   .hip files -> hipcc -c --offload-arch=<arch> -> .obj
#                                               -> custom_kernels_<arch>.{dll,so}

cmake_minimum_required(VERSION 3.18)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/hip_utils.cmake)

# Require HIP_ARCHITECTURES to be set (no silent defaults that may not match hardware)
if(NOT HIP_ARCHITECTURES)
    message(FATAL_ERROR
        "[custom_kernels] HIP_ARCHITECTURES is not set.\n"
        "Pass -DHIP_ARCHITECTURES=<arch>[;<arch>...] to cmake (e.g. gfx1100;gfx1151).\n"
        "Run 'rocminfo | grep gfx' or 'hipInfo' to find your GPU architecture.")
endif()
message(STATUS "[custom_kernels] Using HIP_ARCHITECTURES: ${HIP_ARCHITECTURES}")

set(_kernel_sources
    hip/rope_kernel.hip
    hip/gqa_kernel.hip
    hip/paged_attention_kernel.hip
    hip/multi_head_attention_kernel.hip
    hip/gemm_wmma_kernel.hip
    hip/gemm_kernel.hip
    hip/elementwise_sub_kernel.hip
    hip/elementwise_reciprocal_kernel.hip
    hip/elementwise_sqrt_kernel.hip
    hip/elementwise_gelu_kernel.hip
    hip/bias_gelu_kernel.hip
    hip/fast_gelu_kernel.hip
    hip/leaky_relu_kernel.hip
    hip/prelu_kernel.hip
    hip/lrn_kernel.hip
    hip/trilu_kernel.hip
    hip/swish_kernel.hip
    hip/pow_kernel.hip
    hip/swiglu_kernel.hip
    hip/geglu_kernel.hip
    hip/gemm_geglu_kernel.hip
    hip/softplus_kernel.hip
    hip/elementwise_where_kernel.hip
    hip/elementwise_bitwise_kernel.hip
    hip/qelementwise_kernel.hip
    hip/reduce_product_kernel.hip
    hip/sinkhorn_norm_kernel.hip
    hip/qmatmul_kernel.hip
    hip/qgemm_kernel.hip
    hip/qconv_kernel.hip
    hip/qlinear_conv_kernel.hip
    hip/qlinear_matmul_kernel.hip
    hip/elementwise_unary_kernel.hip
    hip/isnan_kernel.hip
    hip/elementwise_binary_kernel.hip  # Mul/Add/Min/Max/Div/Mod/Equal/Less
    hip/tile_kernel.hip
    hip/expand_kernel.hip
    hip/gather_nd_kernel.hip
    hip/cumsum_kernel.hip
    hip/pad_kernel.hip
    hip/layer_norm_kernel.hip
    hip/instance_norm_kernel.hip
    hip/batch_norm_kernel.hip
    hip/group_norm_kernel.hip
    hip/rms_norm_kernel.hip
    hip/hyper_connection_kernel.hip
    hip/skip_rms_norm_kernel.hip
    hip/cast_kernel.hip
    hip/range_kernel.hip
    hip/gather_kernel.hip
    hip/gather_elements_kernel.hip
    hip/top_k_kernel.hip
    hip/random_normal_like_kernel.hip
    hip/arg_max_kernel.hip
    hip/scatter_elements_kernel.hip
    hip/compress_kernel.hip
    hip/one_hot_kernel.hip
    hip/ngram_hash_mapping_kernel.hip
    hip/reduce_sum_kernel.hip
    hip/pool_kernel.hip
    hip/conv_kernel.hip
    hip/matmul_i32_kernel.hip
    hip/conv_transpose_kernel.hip
    hip/resize_kernel.hip
    hip/grid_sample_kernel.hip
    hip/roi_align_kernel.hip
    hip/global_pool_kernel.hip
    hip/matmul_nbits_kernel.hip
    hip/gemv_kn_kernel.hip
    hip/gemv_f32_kernel.hip
    hip/dequant_bnb4_kernel.hip
    hip/qmoe_kernel.hip
    hip/qmoe_ragged_mm_kernel.hip
    hip/qmoe_amd_kernel.hip
    hip/linear_attention_kernel.hip
    hip/gated_delta_net_kernel.hip
    hip/dynamic_sparse_attention_kernel.hip
    hip/sparse_attention_indexer_kernel.hip
    hip/packed_sparse_attention_indexer_kernel.hip
    hip/transpose_kernel.hip
    hip/causal_conv_step_kernel.hip
    hip/varlen_causal_conv_kernel.hip
    hip/slice_kernel.hip
    hip/scatter_nd_kernel.hip
    hip/gather_block_quantized_kernel.hip
    hip/qdq_kernel.hip
    hip/softmax_kernel.hip
    hip/winograd_weight_kernel.hip
    # Winograd F(2x2, 3x3) conv entry; the instances are added per arch below.
    hip/winograd/winograd_conv_kernel.hip
    hip/scaled_masked_softmax_kernel.hip
    hip/nonzero_kernel.hip
    hip/strided_copy_kernel.hip
    hip/concat_kernel.hip
    hip/tensor_scatter_kernel.hip
    hip/kv_seqlen_kernel.hip
)
# Winograd F(2x2, 3x3) conv instances (hip/winograd/winograd_f23_wmma.h).
# They build at -O3, as the measurements behind the instance list do; their
# register allocation sits at the 256-VGPR limit. The template needs C++17
# (hipcc defaults to C++14 here).
set(_winograd_instance_sources
    hip/winograd/winograd_conv_nw4.hip
    hip/winograd/winograd_conv_nw8.hip
)
set_source_files_properties(${_winograd_instance_sources}
    PROPERTIES COMPILE_OPTIONS "-O3;-std=c++17")
# The hipcc custom commands (the Windows build, cmake/hip_utils.cmake) do not
# scan for included headers, so name the Winograd headers as dependencies of
# the sources that include them: an edit of the kernel template or of the
# filter-store format (hip_custom_kernels.h) then rebuilds the instances, the
# entry point and the filter transform together.
set(_winograd_abi_header ${CMAKE_CURRENT_SOURCE_DIR}/include/hip_custom_kernels.h)
set(_winograd_entry_headers
    ${_winograd_abi_header}
    ${CMAKE_CURRENT_SOURCE_DIR}/hip/winograd/winograd_conv.h
)
set(_winograd_instance_headers
    ${_winograd_entry_headers}
    ${CMAKE_CURRENT_SOURCE_DIR}/hip/winograd/winograd_conv_impl.h
    ${CMAKE_CURRENT_SOURCE_DIR}/hip/winograd/winograd_f23_wmma.h
)
set_source_files_properties(${_winograd_instance_sources}
    PROPERTIES OBJECT_DEPENDS "${_winograd_instance_headers}")
set_source_files_properties(hip/winograd/winograd_conv_kernel.hip
    PROPERTIES OBJECT_DEPENDS "${_winograd_entry_headers}")
set_source_files_properties(hip/winograd_weight_kernel.hip
    PROPERTIES OBJECT_DEPENDS "${_winograd_abi_header}")
set(_winograd_include_dirs ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The kernels of llama.cpp's ggml path, built with it (HIPDNN_EP_BUILD_GGML).
set(_ggml_kernel_sources
    hip/hyper_connection/hyper_connection_q8_1_kernel.hip
    hip/ggml_gemv/ggml_gemv_kernel.hip
    hip/kquant/kquant_get_rows_kernel.hip
    hip/row_program/row_program_kernel.hip
    hip/kquant/kquant_matmul_kernel.hip
    hip/kquant/kquant_mmq_iquant.hip
    hip/kquant/kquant_mmq_k_quant.hip
    hip/kquant/kquant_mmq_kernel.hip
    hip/kquant/kquant_mmq_plan.hip
    hip/kquant/kquant_mmq_small_block.hip
    hip/ssm_conv/ssm_conv_ggml_kernel.hip
    hip/set_rows/set_rows_kernel.hip
    hip/sparse_attention/sparse_attention_kernel.hip
    hip/strided_gather/strided_gather_kernel.hip
    hip/prefetch/prefetch_kernel.hip
    hip/ssm_scan/ssm_scan_kernel.hip
    hip/token_major_gqa/token_major_gqa_decode.hip
    hip/token_major_gqa/token_major_gqa_kernel.hip
    hip/token_major_gqa/token_major_gqa_plan.hip
    hip/token_major_gqa/token_major_gqa_tile.hip
    hip/token_major_gqa/token_major_gqa_wmma.hip
)
if(HIPDNN_EP_BUILD_GGML)
    list(APPEND _kernel_sources ${_ggml_kernel_sources})
endif()

# MatMulNBits offline autotune table.
#
# The tables are embedded here in custom_kernels_<arch>.dll (as is GQA below).
# A gfx*-generic DLL carries every family member's table that exists on disk
# (see _lut_arch_members); at load compatible() keeps the one whose gpu_arch
# matches the device and ignores the rest, so each member ISA gets its own table
# and the others fall back to runtime autotune -- no cross-arch mixing.
#
# Only the checked-in lut/<arch>.fb files ship; the linkable blob registry
# (kMatmulNbitsLutBlobs[]) is generated from them below with pure CMake
# (file(READ ... HEX)) -- the hip-ep build does not require Python, and no
# generated .cpp is committed (the arrays are just the .fb bytes). An arch with
# no measured table still builds -- _emit_lut_registry emits an empty registry
# (BlobCount 0) -- so the loader finds no table and every shape falls through to
# the runtime sweep. Shipping a new arch is a table addition (a .fb), never a
# build break. (tools/empty_lut_data.cpp is only for the manual sweep driver.)
set(_matmul_nbits_autotune_dir ${CMAKE_CURRENT_SOURCE_DIR}/hip/autotune/matmul_nbits)

# Maps a build arch to the concrete family members whose LUT may ship in its
# DLL. Mirrors genericTargetFor() in backend-mlir-compiler/custom-op-mlir/src/
# LlvmIrJit.cpp: a gfx*-generic DLL runs on every member ISA, so it carries each
# member's table that exists on disk and the loader picks the one matching the
# live device by gpu_arch. A concrete arch maps to itself.
function(_lut_arch_members arch out_var)
    if(arch STREQUAL "gfx9-generic")
        set(_m gfx900 gfx902 gfx904 gfx906 gfx909 gfx90c)
    elseif(arch STREQUAL "gfx9-4-generic")
        set(_m gfx942 gfx950)
    elseif(arch STREQUAL "gfx10-1-generic")
        set(_m gfx1010 gfx1011 gfx1012 gfx1013)
    elseif(arch STREQUAL "gfx10-3-generic")
        set(_m gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036)
    elseif(arch STREQUAL "gfx11-generic")
        set(_m gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153)
    elseif(arch STREQUAL "gfx11-7-generic")
        set(_m gfx1170 gfx1171 gfx1172)
    elseif(arch STREQUAL "gfx12-generic")
        set(_m gfx1200 gfx1201)
    else()
        set(_m ${arch})
    endif()
    set(${out_var} ${_m} PARENT_SCOPE)
endfunction()

# Generates a .cpp embedding every existing lut/<member>.fb for `arch` as a blob
# registry: <sym>Blobs[] / <sym>BlobSizes[] / <sym>BlobCount. The loader loads
# the first blob whose gpu_arch matches the device (compatible() rejects the
# rest), so a single gfx*-generic DLL serves each member arch its own table with
# no cross-arch mixing. Members with no lut/<member>.fb are skipped; an arch that
# matches none yields an empty (count 0) registry and every shape autotunes --
# never a build error.
function(_emit_lut_registry arch lut_dir sym out_var)
    _lut_arch_members(${arch} _members)
    set(_arrays "")
    set(_ptrs "")
    set(_sizes "")
    set(_count 0)
    foreach(_m IN LISTS _members)
        set(_fb ${lut_dir}/lut/${_m}.fb)
        if(EXISTS ${_fb})
            # Re-run configure if a table changes, keeping the generated source
            # in sync with the checked-in .fb.
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_fb})
            file(READ ${_fb} _hex HEX)
            string(LENGTH "${_hex}" _len)
            math(EXPR _n "${_len} / 2")
            string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _body "${_hex}")
            string(APPEND _arrays "static const unsigned char _blob_${_m}[] = {${_body}};\n")
            string(APPEND _ptrs "  _blob_${_m},\n")
            string(APPEND _sizes "  ${_n},\n")
            math(EXPR _count "${_count} + 1")
        endif()
    endforeach()
    set(_gen ${CMAKE_CURRENT_BINARY_DIR}/${sym}_data_${arch}.cpp)
    if(_count EQUAL 0)
        message(STATUS
            "[custom_kernels] no ${sym} LUT for ${arch}; "
            "shapes will fall back to the runtime autotune")
        file(WRITE ${_gen}
"// Auto-generated by lib/Runtime/Kernels/CMakeLists.txt; do not edit, do not commit.\n"
"#include <cstddef>\n"
"extern \"C\" const unsigned char* const ${sym}Blobs[1] = {nullptr};\n"
"extern \"C\" const size_t ${sym}BlobSizes[1] = {0};\n"
"extern \"C\" const size_t ${sym}BlobCount = 0;\n")
    else()
        file(WRITE ${_gen}
"// Auto-generated by lib/Runtime/Kernels/CMakeLists.txt; do not edit, do not commit.\n"
"#include <cstddef>\n"
"${_arrays}"
"extern \"C\" const unsigned char* const ${sym}Blobs[] = {\n${_ptrs}};\n"
"extern \"C\" const size_t ${sym}BlobSizes[] = {\n${_sizes}};\n"
"extern \"C\" const size_t ${sym}BlobCount = ${_count};\n")
    endif()
    set(${out_var} ${_gen} PARENT_SCOPE)
endfunction()

function(_matmul_nbits_lut_data_source arch out_var)
    _emit_lut_registry(${arch} ${_matmul_nbits_autotune_dir} kMatmulNbitsLut _gen)
    set(${out_var} ${_gen} PARENT_SCOPE)
endfunction()

# GQA offline autotune table + resolver.
#
# Both the table (lut/<arch>.fb) and the resolver (gqa_autotune.cpp) ride inside
# this per-arch DLL, next to gqa_kernel.hip. The resolver reads the table as an
# in-DLL data symbol; real/gqa.cpp (bitcode) reaches the resolver through the
# exported hip_gqa_autotune_* shims. This replaces the old runtime.bc embedding
# -- a data symbol does not cross the JIT boundary safely on Windows, so the
# table had to move in with its consumer.
#
# Only the checked-in lut/<arch>.fb files ship; the linkable blob registry
# (kGqaLutBlobs[]) is generated from them below with pure CMake (file(READ ...
# HEX)) -- the hip-ep build needs no Python, and no generated .cpp is committed
# (the arrays are just the .fb bytes). Mirrors matmul_nbits: a gfx*-generic DLL
# embeds every family member's table, and compatible() picks the device's at
# load. An arch with no measured table yields an empty registry, so the loader
# finds no table and every shape falls to the heuristic. Shipping a new arch is
# a table addition, never a build break.
set(_gqa_autotune_dir ${CMAKE_CURRENT_SOURCE_DIR}/hip/autotune/gqa)

# wrap_gemm's offline hipBLASLt LUT, built as GQA's: the tables
# (hip/autotune/hipblaslt_gemm/lut/<arch>.fb) and their resolver ride in this
# DLL, and real/gemm.cpp (bitcode) reaches them through the exported
# hip_hipblaslt_gemm_lut_* functions. A gfx*-generic DLL embeds every family
# member's table; the caller picks the one for its GPU and hipBLASLt build.
set(_hipblaslt_gemm_lut_dir ${CMAKE_CURRENT_SOURCE_DIR}/hip/autotune/hipblaslt_gemm)

function(_gqa_lut_data_source arch out_var)
    _emit_lut_registry(${arch} ${_gqa_autotune_dir} kGqaLut _gen)
    set(${out_var} ${_gen} PARENT_SCOPE)
endfunction()

# Gemm offline autotune table -- same per-arch embedding as MatMulNBits above.
# Only the checked-in lut/<arch>.fb ships; the linkable kGemmLutData[] symbol is
# generated from it below with pure CMake (file(READ ... HEX)), so the hip-ep
# build needs no Python and no generated .cpp is committed. An arch with no
# measured table still builds via tools/empty_lut_data.cpp: the loader finds no
# table and every shape falls through to the heuristic / runtime sweep.
set(_gemm_autotune_dir ${CMAKE_CURRENT_SOURCE_DIR}/hip/autotune/gemm)

function(_gemm_lut_data_source arch out_var)
    set(_lut_arch ${arch})
    if(arch STREQUAL "gfx11-generic")
        set(_lut_arch gfx1151)
    endif()
    set(_fb ${_gemm_autotune_dir}/lut/${_lut_arch}.fb)
    if(EXISTS ${_fb})
        # Re-run CMake configure if the table changes, so the generated source
        # below stays in sync with the checked-in .fb.
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_fb})
        file(READ ${_fb} _hex HEX)
        string(LENGTH "${_hex}" _len)
        math(EXPR _n "${_len} / 2")
        # Each byte "nn" -> "0xnn,". The trailing comma before '}' is valid C++;
        # one long line is fine (compiled by hipcc/clang, no line-length limit).
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _body "${_hex}")
        set(_gen ${CMAKE_CURRENT_BINARY_DIR}/gemm_lut_data_${arch}.cpp)
        file(WRITE ${_gen}
"// Auto-generated from ${_lut_arch}.fb by lib/Runtime/Kernels/CMakeLists.txt; do not edit, do not commit.\n"
"#include <cstddef>\n"
"extern \"C\" const unsigned char kGemmLutData[] = {${_body}};\n"
"extern \"C\" const size_t kGemmLutData_size = ${_n};\n")
        set(${out_var} ${_gen} PARENT_SCOPE)
    else()
        message(STATUS
            "[custom_kernels] no Gemm LUT for ${arch}; "
            "shapes will fall back to the heuristic / runtime autotune")
        set(${out_var}
            ${_gemm_autotune_dir}/tools/empty_lut_data.cpp
            PARENT_SCOPE)
    endif()
endfunction()

# The ggml path's kernel tables + resolvers (HIPDNN_EP_BUILD_GGML), built as
# GQA's: hip_token_major_gqa's kernel choice (autotune/token_major_gqa) and
# K-quant MMQ's tile width (autotune/kquant_mmq) and MMVQ's launch
# (autotune/kquant_mmvq), each lut/<arch>.fb embedded
# by _emit_lut_registry; an arch without one gets an empty registry and the
# resolvers' heuristics.
set(_token_major_gqa_autotune_dir
    ${CMAKE_CURRENT_SOURCE_DIR}/hip/autotune/token_major_gqa)
set(_kquant_mmq_autotune_dir ${CMAKE_CURRENT_SOURCE_DIR}/hip/autotune/kquant_mmq)
set(_kquant_mmvq_autotune_dir
    ${CMAKE_CURRENT_SOURCE_DIR}/hip/autotune/kquant_mmvq)

function(_ggml_autotune_sources arch out_var)
    set(_sources "")
    foreach(_pair IN ITEMS "token_major_gqa;kTokenMajorGqaLut" "kquant_mmq;kKquantMmqLut" "kquant_mmvq;kKquantMmvqLut")
        list(GET _pair 0 _name)
        list(GET _pair 1 _symbol)
        set(_dir ${_${_name}_autotune_dir})
        if(EXISTS "${_dir}/${_name}_autotune.cpp")
            _emit_lut_registry(${arch} ${_dir} ${_symbol} _registry)
            list(APPEND _sources ${_dir}/${_name}_autotune.cpp ${_registry})
        endif()
    endforeach()
    set(${out_var} ${_sources} PARENT_SCOPE)
endfunction()

# One SHARED target per arch. Each builds a fatbin with that single slice;
# OFFLOAD_ARCHS narrows the global list to one element so the resulting
# DLL/SO is not bloated with code for archs the consumer won't load.
if(HIP_EP_TURBOQUANT_ENABLED)
    list(APPEND _kernel_sources hip/turboquant_kernel.hip)
endif()

if(HIP_EP_RING_ENABLED)
    list(APPEND _kernel_sources hip/ring/ring_gqa.hip)
endif()
if(HIP_EP_KV_PARETO_ENABLED)
    list(APPEND _kernel_sources hip/kv_pareto/kv_pareto_k8v8.hip)
endif()

set(_paged_attention_autotune_dir ${CMAKE_CURRENT_SOURCE_DIR}/hip/autotune/paged_attention)
set(_sparse_paged_attention_autotune_dir ${CMAKE_CURRENT_SOURCE_DIR}/hip/autotune/sparse_paged_attention)
set_source_files_properties(hip/dynamic_sparse_attention_kernel.hip PROPERTIES
    OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/hip/autotune/sparse_paged_attention/sparse_paged_attention_autotune.h;${CMAKE_CURRENT_SOURCE_DIR}/include/sparse_paged_attention_config.h")
set_source_files_properties(hip/autotune/sparse_paged_attention/sparse_paged_attention_autotune.cpp PROPERTIES
    OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/hip/autotune/sparse_paged_attention/sparse_paged_attention_autotune.h;${CMAKE_CURRENT_SOURCE_DIR}/include/sparse_paged_attention_config.h;${CMAKE_BINARY_DIR}/schemas/sparse_paged_attention_autotune_generated.h")
foreach(_arch IN LISTS HIP_ARCHITECTURES)
    set(_ring_device_enabled 0)
    # gfx11-generic also runs on Strix Halo. Compile Ring into that release
    # slice, but retain the gfx1151-only device guard in ring_gqa.hip.
    if(_arch STREQUAL "gfx1151" OR _arch STREQUAL "gfx11-generic")
        set(_ring_device_enabled 1)
    endif()
    set(_ring_compile_options -DHIP_EP_TURBOQUANT_ENABLED=${HIP_EP_TURBOQUANT_ENABLED})
    if(HIP_EP_RING_ENABLED)
        list(APPEND _ring_compile_options
            -DHIP_EP_RING_ENABLED=${HIP_EP_RING_ENABLED}
            -DHIP_EP_RING_DEVICE_ENABLED=${_ring_device_enabled})
    endif()
    # KV-Pareto is validated on Strix Halo. gfx11-generic also runs there, so
    # the release slice carries the kernels too; the gfx1151 device guard in
    # kv_pareto_k8v8.hip still rejects other GPUs. Other slices get stubs.
    set(_kv_pareto_device_enabled 0)
    if(_arch STREQUAL "gfx1151" OR _arch STREQUAL "gfx11-generic")
        set(_kv_pareto_device_enabled 1)
    endif()
    set(_kv_pareto_compile_options "")
    if(HIP_EP_KV_PARETO_ENABLED)
        list(APPEND _kv_pareto_compile_options
            -DHIP_EP_KV_PARETO_ENABLED=${HIP_EP_KV_PARETO_ENABLED}
            -DHIP_EP_KV_PARETO_DEVICE_ENABLED=${_kv_pareto_device_enabled})
    endif()
    set(_compile_options ${_ring_compile_options})
    # Winograd conv instances. The kernel has two WMMA operand formats, and
    # the slice selects one by the WMMA generation of its arch, not by the
    # gfx11/gfx12 name (winograd_f23_wmma.h checks that the two agree):
    # - gfx11 format: in the gfx11 series the compiler emits Winograd for
    #   gfx1151 only of this format (winogradKernelSupportsArch), so the
    #   slices a gfx1151 loads (gfx1151, gfx11-generic) link the instances
    #   compiled for gfx1151 alone (custom_kernels_winograd_gfx1151 below):
    #   what was measured, with no gfx11-generic spills. The other kernels of
    #   the slice keep its arch; the HIP runtime picks the code object per
    #   translation unit.
    # - gfx12 format (gfx1170-gfx1172, which are gfx11 parts, and gfx12): the
    #   slice builds the instances for its own arch. gfx11-7-generic and
    #   gfx12-generic compile to the same code as their members.
    # Winograd is on by default where the arch's parameter set says so
    # (gfx1151, gfx1200, gfx1201); gfx117x, which has instances too, needs
    # HIPDNN_EP_WINOGRAD=1. Every other slice builds the entry point without
    # instances (it returns -2). The compiler emits Winograd for no other
    # arch by default; with HIPDNN_EP_WINOGRAD=1 it also does for the other
    # gfx12 parts (winogradKernelSupportsArch), whose slices have no
    # instances here, so a run then fails with the entry point's error.
    set(_winograd_link_gfx1151 OFF)
    set(_arch_kernel_sources ${_kernel_sources})
    if(_arch STREQUAL "gfx1151" OR _arch STREQUAL "gfx11-generic")
        set(_winograd_link_gfx1151 ON)
    elseif(_arch MATCHES "^gfx117[0-2]$|^gfx11-7-generic$|^gfx12-generic$|^gfx120[01]$")
        list(APPEND _arch_kernel_sources ${_winograd_instance_sources})
        list(APPEND _compile_options
            -DHIP_WINOGRAD_DEVICE_ENABLED=1
            -DHIP_WINOGRAD_DEVICE_GFX11=0)
    else()
        list(APPEND _compile_options -DHIP_WINOGRAD_NO_INSTANCES=1)
    endif()
    if(_winograd_link_gfx1151 AND NOT TARGET custom_kernels_winograd_gfx1151)
        set(_winograd_compile_options
            -DHIP_WINOGRAD_DEVICE_ENABLED=1
            -DHIP_WINOGRAD_DEVICE_GFX11=1)
        hip_add_library(custom_kernels_winograd_gfx1151 STATIC
                ${_winograd_instance_sources}
            INCLUDE_DIRECTORIES ${_winograd_include_dirs}
            COMPILE_OPTIONS ${_winograd_compile_options}
            OFFLOAD_ARCHS gfx1151
        )
        if(NOT WIN32)
            target_compile_options(custom_kernels_winograd_gfx1151 PRIVATE
                ${_winograd_compile_options})
        endif()
        set_target_properties(custom_kernels_winograd_gfx1151 PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            FOLDER "custom_kernels"
        )
    endif()
    if(HIPDNN_EP_BUILD_GGML)
        # MMQ runs on gfx1151 only, from either slice a gfx1151 loads: its own
        # or the gfx11-generic release one. kquant_mmq_device.h generates the
        # device code, and the launcher reports MMQ supported, only where this
        # is 1, so the two cannot disagree.
        set(_kquant_mmq_device_enabled 0)
        if(_arch STREQUAL "gfx1151" OR _arch STREQUAL "gfx11-generic")
            set(_kquant_mmq_device_enabled 1)
        endif()
        list(APPEND _compile_options
            -DHIP_KQUANT_MMQ_DEVICE_ENABLED=${_kquant_mmq_device_enabled})
    endif()
    set(_target custom_kernels_${_arch})
    _matmul_nbits_lut_data_source(${_arch} _matmul_lut_src)
    _gqa_lut_data_source(${_arch} _gqa_lut_src)
    _gemm_lut_data_source(${_arch} _gemm_lut_src)
    _emit_lut_registry(${_arch} ${_hipblaslt_gemm_lut_dir} kHipblasltGemmLut _hipblaslt_gemm_lut_src)
    set(_ggml_autotune_src "")
    if(HIPDNN_EP_BUILD_GGML)
        _ggml_autotune_sources(${_arch} _ggml_autotune_src)
    endif()
    _emit_lut_registry(${_arch} ${_paged_attention_autotune_dir} kPagedAttentionLut _paged_lut_src)
    _emit_lut_registry(${_arch} ${_sparse_paged_attention_autotune_dir} kSparsePagedAttentionLut _sparse_paged_lut_src)
    hip_add_library(${_target} SHARED ${_arch_kernel_sources}
            ${_matmul_nbits_autotune_dir}/matmul_nbits_autotune.cpp
            ${_matmul_lut_src}
            ${_gqa_autotune_dir}/gqa_autotune.cpp
            ${_gqa_lut_src}
            ${_gemm_autotune_dir}/gemm_autotune.cpp
            ${_gemm_lut_src}
            ${_hipblaslt_gemm_lut_dir}/hipblaslt_gemm_lut.cpp
            ${_hipblaslt_gemm_lut_src}
            ${_ggml_autotune_src}
            ${_paged_attention_autotune_dir}/paged_attention_autotune.cpp
            ${_paged_lut_src}
            ${_sparse_paged_attention_autotune_dir}/sparse_paged_attention_autotune.cpp
            ${_sparse_paged_lut_src}
        INCLUDE_DIRECTORIES
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            # hip/kquant_abi.h, shared with the compiler.
            ${PROJECT_SOURCE_DIR}/include
            # The autotune tables' *_autotune_generated.h; flatbuffers is
            # header-only for reading, so no link library needed.
            ${CMAKE_BINARY_DIR}/schemas
            $<TARGET_PROPERTY:flatbuffers::flatbuffers,INTERFACE_INCLUDE_DIRECTORIES>
        COMPILE_OPTIONS ${_compile_options} ${_kv_pareto_compile_options}
        OFFLOAD_ARCHS
            ${_arch}
        DEPENDS
            HipSchemas
    )
    if(NOT WIN32)
        target_compile_options(${_target} PRIVATE ${_compile_options})
    endif()
    if(HIP_EP_KV_PARETO_ENABLED AND NOT WIN32)
        target_compile_options(${_target} PRIVATE ${_kv_pareto_compile_options})
    endif()
    if(_winograd_link_gfx1151)
        target_link_libraries(${_target} PRIVATE custom_kernels_winograd_gfx1151)
    endif()
    set_target_properties(${_target} PROPERTIES
        OUTPUT_NAME custom_kernels_${_arch}
        FOLDER "custom_kernels"
    )
    hipdnn_ep_apply_binary_compliance(${_target}
        DESCRIPTION "AMD GPU Execution Provider kernels (${_arch})")
    install(TARGETS ${_target}
        RUNTIME DESTINATION bin   # Windows .dll co-located with EP .dll
        LIBRARY DESTINATION lib   # Linux .so co-located with EP .so
        ARCHIVE DESTINATION lib   # Windows import lib; unused by the EP but harmless
    )
    message(STATUS "[custom_kernels] Adding per-arch SHARED target: ${_target}")
endforeach()

# Export include directory for Runtime bitcode compilation
set(HIP_CUSTOM_KERNELS_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include" PARENT_SCOPE)

# Export resolved HIP device-compiler handles for GPU-free compile-time guards
# under test/kernel_guards/ (which run in a sibling CMake directory scope).
if(WIN32)
    set(HIP_EP_KERNEL_GUARD_CLANG "${HIP_CLANG_EXECUTABLE}"
        CACHE INTERNAL "HIP clang executable for test/kernel_guards")
    set(HIP_EP_KERNEL_GUARD_DEVICE_LIB_DIR "${HIP_DEVICE_LIB_DIR}"
        CACHE INTERNAL "ROCm amdgcn bitcode directory for test/kernel_guards")
else()
    set(HIP_EP_KERNEL_GUARD_CLANG "${CMAKE_HIP_COMPILER}"
        CACHE INTERNAL "HIP clang executable for test/kernel_guards")
    set(HIP_EP_KERNEL_GUARD_DEVICE_LIB_DIR ""
        CACHE INTERNAL "ROCm amdgcn bitcode directory for test/kernel_guards")
endif()
set(HIP_EP_KERNEL_GUARD_ROCM_PATH "${HIP_PATH}"
    CACHE INTERNAL "ROCm root path for test/kernel_guards")
set(HIP_EP_KERNEL_GUARD_INCLUDE_DIRS "${HIP_INCLUDE_DIR}"
    CACHE INTERNAL "HIP runtime include directories for test/kernel_guards")

# The GQA offline-autotune LUT is embedded per-arch into custom_kernels_<arch>
# above (pure-CMake file(READ ... HEX) of lut/<arch>.fb), alongside its resolver
# gqa_autotune.cpp. No loose file is installed and no per-model/per-compile step
# is needed.

# Header is intentionally NOT installed: the EP-side build always uses the
# in-tree header (lib/Runtime/Kernels/include/hip_custom_kernels.h) so
# the host-side declarations stay in lockstep with the kernel TUs that
# implement them.

# Standalone kernel unit-test executables for the packaging CI
# (BUILD_HIP_KERNEL_UNIT_TESTS, default ON). Their drivers link the
# custom_kernels_<arch> targets above instead of recompiling any .hip file.
# Added from this directory rather than the top level because hip::host and
# the hip_utils.cmake variables (HIP_INCLUDE_DIR, ...) are directory-scoped:
# a sibling directory of this one cannot see them.
if(BUILD_HIP_KERNEL_UNIT_TESTS)
    add_subdirectory(unit_test)
endif()

# Opt-in static-LDS device-only ET_REL code-object target for descriptor-driven
# backends (e.g. DirectX 12 cross-compilation). Off by default so standard ORT
# builds compile each kernel TU only once into custom_kernels_<arch>.
option(HIP_EP_BUILD_ET_REL_KERNELS
    "Build static-LDS device-only ET_REL kernel objects for HIP_ARCHITECTURES"
    OFF)
if(HIP_EP_BUILD_ET_REL_KERNELS)
    set(_et_rel_ops
        rms_norm skip_rms_norm swiglu cast slice gather rope matmul_nbits gqa)
    set(_et_rel_headers
        ${CMAKE_CURRENT_SOURCE_DIR}/include/hip_custom_kernels.h
        ${CMAKE_CURRENT_SOURCE_DIR}/include/hip_arch_compat.h
        ${CMAKE_CURRENT_SOURCE_DIR}/include/hip_descriptor_plan.h
        ${CMAKE_CURRENT_SOURCE_DIR}/include/debug_log.h)
    set(_et_rel_cc "")
    set(_et_rel_platform_flags "-x" "hip")
    if(WIN32)
        set(_et_rel_cc "${HIP_CLANG_EXECUTABLE}")
        list(APPEND _et_rel_platform_flags
            "--hip-device-lib-path=${HIP_DEVICE_LIB_DIR}")
        if(NOT MSVC_VERSION OR MSVC_VERSION GREATER_EQUAL 1950)
            list(APPEND _et_rel_platform_flags
                "-Xclang" "-fno-cuda-host-device-constexpr")
        endif()
        if(EXISTS "${_MSVC_HIP_CMATH_WORKAROUND_HEADER}")
            list(APPEND _et_rel_platform_flags
                "-include" "${_MSVC_HIP_CMATH_WORKAROUND_HEADER}")
        endif()
    else()
        set(_et_rel_cc "${CMAKE_HIP_COMPILER}")
        list(APPEND _et_rel_platform_flags "--rocm-path=${HIP_PATH}")
    endif()
    foreach(_inc IN LISTS HIP_INCLUDE_DIR)
        list(APPEND _et_rel_platform_flags "-I" "${_inc}")
    endforeach()
    foreach(_arch IN LISTS HIP_ARCHITECTURES)
        set(_et_rel_objs "")
        set(_et_rel_dir "${CMAKE_CURRENT_BINARY_DIR}/et_rel/${_arch}")
        foreach(_op IN LISTS _et_rel_ops)
            set(_src "${CMAKE_CURRENT_SOURCE_DIR}/hip/${_op}_kernel.hip")
            set(_scratch "${_et_rel_dir}/scratch_${_op}")
            set(_raw_obj "${_scratch}/${_op}_kernel-hip-amdgcn-amd-amdhsa-${_arch}.o")
            set(_obj "${_et_rel_dir}/${_op}_kernel.o")
            add_custom_command(
                OUTPUT "${_obj}"
                COMMAND ${CMAKE_COMMAND} -E make_directory "${_scratch}"
                COMMAND "${_et_rel_cc}"
                    ${_et_rel_platform_flags}
                    "--offload-arch=${_arch}" "--cuda-device-only"
                    "--save-temps"
                    "-DHIP_EP_DEVICE_ONLY=1" "-DHIP_EP_STATIC_LDS=1"
                    "-std=c++17" "-O3" "-Wno-ignored-attributes"
                    "-I" "${CMAKE_CURRENT_SOURCE_DIR}/include"
                    "-c" "${_src}" "-o" "${_scratch}/bundled.o"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_raw_obj}" "${_obj}"
                WORKING_DIRECTORY "${_scratch}"
                DEPENDS "${_src}" ${_et_rel_headers}
                COMMENT "Building static-LDS ET_REL kernel ${_op}_kernel.hip (${_arch})"
                VERBATIM)
            list(APPEND _et_rel_objs "${_obj}")
        endforeach()
        add_custom_target(custom_kernels_et_rel_${_arch} ALL
            DEPENDS ${_et_rel_objs})
        set_target_properties(custom_kernels_et_rel_${_arch} PROPERTIES
            FOLDER "custom_kernels")
    endforeach()
endif()
