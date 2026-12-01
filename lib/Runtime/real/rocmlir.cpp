/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "runtime_types.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

// RMT tensor-dump wrapper (wrap_rocmlir_debug): header-only STL only, see below.
#include <atomic>
#include <cstring>
#include <vector>

#include <hip/hip_runtime.h>

// RocMLIR dispatch runtime wrapper (hip.rocmlir).
//
// The generated IR embeds a pre-compiled GPU kernel (ELF/HSACO blob) in
// `kernel_binary`, stages the operand data pointers (inputs first, then output)
// into `kernargs` (a packed buffer of `size` bytes), and passes the launch
// geometry derived from the tuned perfConfig: `block_size` threads per block,
// `grid_size` blocks per grid (rocMLIR's convention, see MIGraphX's
// get_launch_params: global work-items = block_size * grid_size).
//
// The kernel takes its arguments as a single packed buffer, so we hand
// `kernargs` to the driver through the HIP_LAUNCH_PARAM_BUFFER_POINTER "extra"
// config (the module-launch equivalent of MIGraphX gpu::kernel::launch).

namespace {

// Loaded hipModule_t + resolved hipFunction_t for one embedded binary. The
// binary blob is a stable module-level constant, so the (blob pointer, name)
// pair uniquely identifies a kernel across calls; cache to avoid reloading the
// module on every inference.
struct LoadedKernel {
  hipModule_t module = nullptr;
  hipFunction_t func = nullptr;
};

std::mutex g_kernel_cache_mutex;
std::unordered_map<const void *, LoadedKernel> g_kernel_cache;

const LoadedKernel *getOrLoadKernel(const char *kernel_binary,
                                    const char *func_name) {
  std::lock_guard<std::mutex> lock(g_kernel_cache_mutex);
  auto it = g_kernel_cache.find(kernel_binary);
  if (it != g_kernel_cache.end())
    return &it->second;

  LoadedKernel loaded;
  hipError_t err = hipModuleLoadData(&loaded.module, kernel_binary);
  if (err != hipSuccess) {
    fprintf(stderr, "wrap_rocmlir: hipModuleLoadData failed: %s\n",
            hipGetErrorString(err));
    return nullptr;
  }
  err = hipModuleGetFunction(&loaded.func, loaded.module, func_name);
  if (err != hipSuccess) {
    fprintf(stderr, "wrap_rocmlir: hipModuleGetFunction('%s') failed: %s\n",
            func_name, hipGetErrorString(err));
    (void)hipModuleUnload(loaded.module);
    return nullptr;
  }

  auto res = g_kernel_cache.emplace(kernel_binary, loaded);
  return &res.first->second;
}

} // namespace

int wrap_rocmlir_prefill(RuntimeState *state, void *buffer, int64_t count,
                         int64_t element_bytes, uint64_t pattern) {
  // The generated code drops this status, so a failure must also land in the
  // device error flag that inference_compute reads after the stream sync.
  // Otherwise a missed fill or launch leaves stale outputs that look valid.
  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state || count < 0) {
    fprintf(stderr, "Invalid arguments in wrap_rocmlir_prefill\n");
    return finish(-1);
  }
  if (element_bytes != 1 && element_bytes != 2 && element_bytes != 4) {
    fprintf(stderr, "wrap_rocmlir_prefill: unsupported element size %lld\n",
            (long long)element_bytes);
    return finish(-1);
  }
  // An empty tensor may carry a null pointer, as in the other wrappers: filling
  // nothing is a no-op, while a null buffer with elements is an error.
  if (count == 0)
    return 0;
  if (!buffer) {
    fprintf(stderr, "wrap_rocmlir_prefill: null buffer\n");
    return finish(-1);
  }
  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  auto *device = static_cast<hipDeviceptr_t>(buffer);
  size_t n = static_cast<size_t>(count);
  (void)hipGetLastError();
  hipError_t err;
  switch (element_bytes) {
  case 1:
    err = hipMemsetD8Async(device, static_cast<unsigned char>(pattern), n,
                           stream);
    break;
  case 2:
    err = hipMemsetD16Async(device, static_cast<unsigned short>(pattern), n,
                            stream);
    break;
  case 4:
    err = hipMemsetD32Async(
        device, static_cast<int>(static_cast<uint32_t>(pattern)), n, stream);
    break;
  default:
    fprintf(stderr, "wrap_rocmlir_prefill: unsupported element size %lld\n",
            (long long)element_bytes);
    return finish(-1);
  }
  if (err != hipSuccess) {
    fprintf(stderr, "wrap_rocmlir_prefill: hipMemsetD%lldAsync failed: %s\n",
            (long long)(element_bytes * 8), hipGetErrorString(err));
    return finish(-1);
  }
  return 0;
}

int wrap_rocmlir(RuntimeState *state, const char *kernel_binary,
                 char *func_name, int64_t block_size, int64_t grid_size,
                 void *kernargs, size_t size) {
  // The generated code drops this status, so a failure must also land in the
  // device error flag that inference_compute reads after the stream sync.
  // Otherwise a missed fill or launch leaves stale outputs that look valid.
  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_rocmlir\n");
    return finish(-1);
  }

  OP_PROFILE(
      "rocmlir",
      [&] {
        char b[96];
        snprintf(b, sizeof(b), "%s,grid=%lld,block=%lld",
                 func_name ? func_name : "(null)", (long long)grid_size,
                 (long long)block_size);
        return std::string(b);
      },
      state);

  RUNTIME_DEBUG_LOG("[REAL] wrap_rocmlir(func=%s, block_size=%lld, "
                    "grid_size=%lld, kernargs_size=%zu)\n",
                    func_name ? func_name : "(null)", (long long)block_size,
                    (long long)grid_size, size);

  const LoadedKernel *kernel = getOrLoadKernel(kernel_binary, func_name);
  if (!kernel)
    return finish(-1);

  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));

  // The kernel reads its arguments from a single packed buffer; pass it via the
  // driver's "extra" config rather than the per-arg kernelParams array.
  void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, kernargs,
                    HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};

                      

  // Clear any stale last-error before launch so the post-launch check reflects
  // only this dispatch.
  (void)hipGetLastError();


  hipError_t err = hipModuleLaunchKernel(
      kernel->func, static_cast<unsigned>(grid_size), 1, 1,
      static_cast<unsigned>(block_size), 1, 1, /*sharedMemBytes=*/0, stream,
      /*kernelParams=*/nullptr, config);
  if (err != hipSuccess) {
    fprintf(stderr, "wrap_rocmlir: hipModuleLaunchKernel failed: %s\n",
            hipGetErrorString(err));
    return finish(-1);
  }
  hipError_t launchErr = hipGetLastError();
  if (launchErr != hipSuccess) {
    fprintf(stderr, "wrap_rocmlir: kernel launch error: %s\n",
            hipGetErrorString(launchErr));
    return finish(-1);
  }
  return 0;
}

// ---------------------------------------------------------------------------
// RMT kernel-boundary tensor dump (diagnostics only).
//
// IMPORTANT: this file is compiled to bitcode (runtime.bc) and JIT-loaded with
// every model, so it may only use what the JIT can resolve: C stdio, snprintf,
// header-only containers (std::string / std::vector / std::atomic) and HIP
// calls. Do NOT use std::filesystem, iostreams / stringstreams, exceptions,
// std::string::find or <algorithm> searches here: they need the MSVC STL
// import library (__std_fs_*, _Facet_Register, __std_system_error_*,
// __std_find_trivial_*), which the JIT cannot find, and then the model fails
// to load ("JIT session error: Symbols not found").
//
// wrap_rocmlir_debug wraps wrap_rocmlir. With HIP_EP_RMT_DUMP_DIR unset it is
// a plain forward. With it set (the directory must already exist) each launch
// writes these files into that directory:
//   call_<8-digit id>_<kernel>_input_<arg>.bin    operands before the launch
//   call_<8-digit id>_<kernel>_output_<arg>.bin   operands after the launch
//   call_<8-digit id>_<kernel>_tensors.tsv        role, arg_index, dtype,
//                                                 dims, bytes, file
// <arg> is the kernel-arg index (inputs first, then outputs), so with 2 inputs
// and 1 output the logical output 0 is output_2.bin.
// ---------------------------------------------------------------------------
namespace {

struct DebugTensor {
  char role = 'I';
  size_t arg = 0;
  std::string dtype;
  size_t bytes = 0;
  std::string dims;
  std::string onnx_name = "UNKNOWN";
  std::string provenance = "unresolved";
};

std::atomic<uint64_t> g_rmt_debug_call_id{0};

// getenv once, without a function-local static (a dynamically initialised
// static would need the CRT's thread-safe-init helpers in the JIT).
const char *rmt_dump_dir() {
  static std::atomic<int> ready{0};
  static const char *dir = nullptr;
  if (!ready.load(std::memory_order_acquire)) {
    dir = std::getenv("HIP_EP_RMT_DUMP_DIR");
    ready.store(1, std::memory_order_release);
  }
  return dir;
}

std::string join_dump_path(const char *dir, const std::string &name) {
  std::string p(dir);
  if (!p.empty() && p.back() != '/' && p.back() != '\\')
    p += '/';
  return p + name;
}

void sanitize_debug_name(const char *in, char *out, size_t cap) {
  if (!in)
    in = "unnamed";
  size_t i = 0;
  for (; in[i] && i + 1 < cap; ++i) {
    char c = in[i];
    bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '_' || c == '-';
    out[i] = ok ? c : '_';
  }
  out[i] = '\0';
}

// One operand per line: <I|O>|<arg>|<dtype>|<bytes>|<dims>. Returns false if a
// line is malformed.
bool parse_debug_spec(const char *spec, std::vector<DebugTensor> &out) {
  // Plain character loops: std::string::find / std::find use the STL's
  // vectorized helpers (__std_find_trivial_*), which the JIT cannot resolve.
  if (!spec)
    return true;
  const char *p = spec;
  while (*p) {
    const char *eol = p;
    while (*eol && *eol != '\n')
      ++eol;
    if (eol != p) {
      const char *bar[4];
      const char *q = p;
      for (int n = 0; n < 4; ++n) {
        while (q < eol && *q != '|')
          ++q;
        if (q == eol)
          return false;
        bar[n] = q++;
      }
      DebugTensor d;
      if (bar[0] != p + 1 || (*p != 'I' && *p != 'O'))
        return false;
      d.role = *p;
      d.arg = static_cast<size_t>(std::strtoull(bar[0] + 1, nullptr, 10));
      d.dtype.assign(bar[1] + 1, bar[2]);
      d.bytes = static_cast<size_t>(std::strtoull(bar[2] + 1, nullptr, 10));
      // Accept PR #1704's original 5 fields and the new 7-field spec.
      // Avoid std::string::find because runtime.bc is JIT-linked on Windows.
      const char *next = bar[3] + 1;
      while (next < eol && *next != '|')
        ++next;
      d.dims.assign(bar[3] + 1, next);
      if (next < eol) {
        const char *sourceBar = next + 1;
        while (sourceBar < eol && *sourceBar != '|')
          ++sourceBar;
        d.onnx_name.assign(next + 1, sourceBar);
        if (sourceBar < eol)
          d.provenance.assign(sourceBar + 1, eol);
        if (d.onnx_name.empty())
          d.onnx_name = "UNKNOWN";
      }
      out.push_back(std::move(d));
    }
    if (!*eol)
      break;
    p = eol + 1;
  }
  return true;
}

bool dump_rmt_stage(const char *dir, const char *prefix, char stage,
                    void *kernargs, size_t packed_size,
                    const std::vector<DebugTensor> &descs, FILE *index) {
  if (packed_size % sizeof(void *) != 0 || (!kernargs && packed_size != 0))
    return false;
  const size_t n_args = packed_size / sizeof(void *);
  for (const auto &d : descs) {
    if (d.role != stage)
      continue;
    if (d.arg >= n_args)
      return false;
    void *device = nullptr;
    std::memcpy(&device,
                static_cast<const unsigned char *>(kernargs) +
                    d.arg * sizeof(void *),
                sizeof(void *));
    if (d.bytes && !device)
      return false;
    std::vector<unsigned char> host(d.bytes);
    if (d.bytes) {
      // The stream must already have been synchronized by the caller.
      hipError_t e =
          hipMemcpy(host.data(), device, d.bytes, hipMemcpyDeviceToHost);
      if (e != hipSuccess) {
        std::fprintf(stderr, "RMT debug hipMemcpy failed: %s\n",
                     hipGetErrorString(e));
        return false;
      }
    }
    char tail[48];
    std::snprintf(tail, sizeof(tail), "_%s_%llu.bin",
                  stage == 'I' ? "input" : "output",
                  static_cast<unsigned long long>(d.arg));
    const std::string filename = std::string(prefix) + tail;
    const std::string path = join_dump_path(dir, filename);
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) {
      std::fprintf(stderr, "RMT debug: cannot open %s\n", path.c_str());
      return false;
    }
    bool ok = true;
    if (d.bytes)
      ok = std::fwrite(host.data(), 1, d.bytes, f) == d.bytes;
    if (std::fclose(f) != 0)
      ok = false;
    if (!ok)
      return false;
    std::fprintf(index, "%c\t%llu\t%s\t%s\t%llu\t%s\t%s\t%s\n",
                  stage, static_cast<unsigned long long>(d.arg),
                  d.dtype.c_str(), d.dims.c_str(),
                  static_cast<unsigned long long>(d.bytes), filename.c_str(),
                  d.onnx_name.c_str(), d.provenance.c_str());
  }
  return true;
}

} // namespace

int wrap_rocmlir_debug(RuntimeState *state, const char *kernel_binary,
                       char *func_name, int64_t block_size, int64_t grid_size,
                       void *kernargs, size_t size, const char *tensor_spec) {
  const char *dir = rmt_dump_dir();
  if (!dir || !*dir)
    return wrap_rocmlir(state, kernel_binary, func_name, block_size,
                        grid_size, kernargs, size);
  // HIP_EP_RMT_DUMP_DIR is the ONLY RMT dump switch. If enabled, both the
  // kernel launch log and input/output tensor dumps are produced here.
  std::fprintf(stderr,
               "[RMT-DUMP] kernel=%s grid=%lld block=%lld "
               "kernargs_size=%zu\n",
               func_name ? func_name : "(null)",
               static_cast<long long>(grid_size),
               static_cast<long long>(block_size), size);

  FILE *index = nullptr;
  auto finish = [&](int rc, const char *why) -> int {
    if (index)
      std::fclose(index);
    if (rc != 0 && why) {
      std::fprintf(stderr, "RMT tensor dump failed: %s\n", why);
      if (state)
        hipdnn_ep_state_set_error_flag(state, -1);
    }
    return rc;
  };
  if (!state)
    return finish(-1, "null state");

  std::vector<DebugTensor> descs;
  if (!parse_debug_spec(tensor_spec, descs))
    return finish(-1, "malformed tensor spec");

  const uint64_t call_id = g_rmt_debug_call_id.fetch_add(1);
  char kname[96];
  sanitize_debug_name(func_name, kname, sizeof(kname));
  char prefix[160];
  std::snprintf(prefix, sizeof(prefix), "call_%08llu_%s",
                static_cast<unsigned long long>(call_id), kname);

  const std::string index_path =
      join_dump_path(dir, std::string(prefix) + "_tensors.tsv");
  index = std::fopen(index_path.c_str(), "w");
  if (!index) {
    std::fprintf(stderr, "RMT debug: cannot open %s\n", index_path.c_str());
    return finish(-1, "cannot create metadata file (does the directory in "
                      "HIP_EP_RMT_DUMP_DIR exist?)");
  }
  std::fputs("role\targ_index\tdtype\tdims\tbytes\tfile\t"
             "onnx_name\tprovenance\n", index);

  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  // Stream sync also completes upstream producers and any RMT prefill calls.
  if (hipStreamSynchronize(stream) != hipSuccess)
    return finish(-1, "input stream synchronization");
  if (!dump_rmt_stage(dir, prefix, 'I', kernargs, size, descs, index))
    return finish(-1, "input copy/write");

  int ret = wrap_rocmlir(state, kernel_binary, func_name, block_size,
                         grid_size, kernargs, size);
  if (ret != 0)
    return finish(ret, nullptr);
  if (hipStreamSynchronize(stream) != hipSuccess)
    return finish(-1, "output stream synchronization");
  if (!dump_rmt_stage(dir, prefix, 'O', kernargs, size, descs, index))
    return finish(-1, "output copy/write");
  return finish(0, nullptr);
}
