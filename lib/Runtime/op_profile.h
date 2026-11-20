/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#pragma once
// Per-operator GPU profiling (gated on HIPDNN_EP_PERF env var).
//
// Usage: add OP_PROFILE("opname", shape_lambda, state) at the top of each
// runtime wrapper. The shape_lambda is a callable returning std::string,
// invoked only when profiling or ROCTx is active — zero overhead when disabled.
//
// Timing model (single, low-distortion): per inference one "epoch" event is
// recorded on the stream, then one fenceless marker event per op. Each op's GPU
// time is the gap between its marker and the previous one on the (in-order)
// stream, resolved in bulk after the per-inference stream sync -- one fenceless
// record per op, no per-op start/stop pair and no per-op stream sync.

#include "debug_log.h"
#include "hipdnn_ep_runtime.h"
#include <chrono>
#include <optional>
#include <runtime_types.h> // Select backend via include paths.
#include <string>
#include <utility>

struct OpProfileState;

OpProfileState *op_profile_create();
void op_profile_destroy(OpProfileState *ps);
void op_profile_reset(OpProfileState *ps);
void op_profile_resolve_and_print(OpProfileState *ps);
void op_profile_add_pending(OpProfileState *ps, const std::string &name,
                            const std::string &shape, int markerIndex,
                            double cpuMs, int64_t bytes = 0,
                            double cpuStartUs = 0.0, int startMarkerIndex = -1);
// Add H2D/Compute/D2H pipeline spans (ms) for the most recently resolved
// inference to the chrome trace's dedicated tracks. No-op unless tracing is on.
void op_profile_add_io_spans(OpProfileState *ps, double h2dMs, int64_t h2dBytes,
                             double computeMs, double d2hMs, int64_t d2hBytes);
// Record the per-inference epoch event (once, on the first op) plus acquire a
// fenceless marker per op; per-op GPU time is derived by differencing markers
// against the epoch on the in-order stream.
void op_profile_ensure_epoch(OpProfileState *ps, hipStream_t stream);
int op_profile_acquire_marker(OpProfileState *ps);
hipEvent_t op_profile_get_marker_event(OpProfileState *ps, int index);
// Memory roofline peak (GB/s) used for the chrome trace's %peak arg. Currently
// a hardcoded constant (see op_profile.cpp).
double op_profile_roofline_gbps();
void op_profile_add_cpu(OpProfileState *ps, const std::string &name,
                        double cpuMs);
void op_profile_add_cpu_total(OpProfileState *ps, const std::string &name,
                              double cpuStartUs, double cpuMs);
bool op_profile_is_active(OpProfileState *ps);

// Family filter (HIPDNN_EP_PERF_OPS=name[,name...], which also turns PERF on).
// Unset: every op is profiled with the single-marker differencing above. Set:
// only the named ops are profiled, and each gets its own start+end marker
// pair, because differencing against the previous profiled op would charge it
// with every unprofiled op enqueued in between. Fewer markers means less
// distortion of the family being measured; the other families go untimed.
bool op_profile_filtered();
bool op_profile_selected(const char *opname);

// Host timeline (HIPDNN_EP_HOST_TIMELINE=<prefix>). Appends the host entry and
// exit of every per-Compute stream sync to <prefix>.sync.<pid>.csv on the
// op_profile_us_since_epoch axis. Paired with the EP's <prefix>.ep.<pid>.csv
// (MlirCustomOp), it splits each Compute into launch phase and sync wait
// without adding any sync. Independent of PERF. Rows are written in batches
// and on runtime teardown: static destructors are not guaranteed to run in
// the JIT'd runtime.
bool host_timeline_enabled();
void host_timeline_record_sync(const void *stream, double enterUs,
                               double exitUs);
void host_timeline_flush();

// Absolute microseconds on the shared steady_clock axis. A plain time
// conversion tied to no session: the trace axis is process-global, so all
// sessions and inferences land on it without any captured baseline.
inline double
op_profile_us_since_epoch(std::chrono::steady_clock::time_point tp) {
  return std::chrono::duration<double, std::micro>(tp.time_since_epoch())
      .count();
}

struct OpProfileCpuScope {
  OpProfileState *ps;
  std::string name;
  std::chrono::steady_clock::time_point cpuStart;

  OpProfileCpuScope(OpProfileState *p, std::string n)
      : ps(p), name(std::move(n)), cpuStart(std::chrono::steady_clock::now()) {}

  ~OpProfileCpuScope() {
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - cpuStart)
                    .count();
    if (ps)
      op_profile_add_cpu(ps, name, ms);
  }

  OpProfileCpuScope(const OpProfileCpuScope &) = delete;
  OpProfileCpuScope &operator=(const OpProfileCpuScope &) = delete;
};

// Lightweight semantic annotation independent of HIPDNN_EP_PERF. The native
// bridge returns -1 when HIPDNN_EP_ROCTX is disabled or ROCTx is unavailable,
// so the default path is one cheap no-op call and no dynamic allocation.
// RAII keeps ranges balanced across early returns and cleanup gotos.
struct OpRoctxScope {
  bool active = false;
  // Owns the "hip_ep.op.<op> <shape>" label until the pop: ROCTx may keep the
  // pointer. The prefix is the operator level of ktrace's ROCTx naming.
  std::string label;

  explicit OpRoctxScope(const char *name) {
    if (!hipdnn_ep_roctx_enabled() || !name)
      return;
    label = "hip_ep.op.";
    label += name;
    active = hipdnn_ep_roctx_range_push(label.c_str()) >= 0;
  }

  explicit OpRoctxScope(const std::string &name) : OpRoctxScope(name.c_str()) {}

  // Appends the OP_PROFILE shape string, so ops that share a name but differ
  // in shape (prefill vs decode, Q vs FFN projections) get distinct ranges.
  // shape_fn runs only when ROCTx is active.
  template <typename ShapeFn>
  OpRoctxScope(const char *name, ShapeFn &&shape_fn) {
    if (!hipdnn_ep_roctx_enabled() || !name)
      return;
    label = "hip_ep.op.";
    label += name;
    std::string shape = shape_fn();
    if (!shape.empty()) {
      label += ' ';
      label += shape;
    }
    active = hipdnn_ep_roctx_range_push(label.c_str()) >= 0;
  }

  template <typename ShapeFn>
  OpRoctxScope(const std::string &name, ShapeFn &&shape_fn)
      : OpRoctxScope(name.c_str(), std::forward<ShapeFn>(shape_fn)) {}

  ~OpRoctxScope() {
    if (active)
      hipdnn_ep_roctx_range_pop();
  }

  OpRoctxScope(const OpRoctxScope &) = delete;
  OpRoctxScope &operator=(const OpRoctxScope &) = delete;
};

struct OpProfileScope {
  OpProfileState *ps;
  std::string name;
  std::string shape;
  int markerIndex;
  int startMarkerIndex = -1; // filtered mode only (see op_profile_filtered)
  hipStream_t stream;
  int64_t bytes;
  double cpuTsUs = 0.0; // op start, absolute us on the shared trace axis
  std::chrono::steady_clock::time_point cpuStart;

  OpProfileScope(OpProfileState *p, std::string n, std::string sh,
                 hipStream_t s, int mkIdx, int64_t b = 0)
      : ps(p), name(std::move(n)), shape(std::move(sh)), markerIndex(mkIdx),
        stream(s), bytes(b) {
    // Unfiltered: the epoch is recorded by the macro before this op's kernels
    // are enqueued and the op's GPU time is derived from the marker recorded
    // in the destructor -- no start event, no stream sync. Filtered: the
    // previous marker may belong to an unprofiled op, so record our own start.
    if (op_profile_filtered()) {
      startMarkerIndex = op_profile_acquire_marker(ps);
      (void)hipEventRecord(op_profile_get_marker_event(ps, startMarkerIndex),
                           stream);
    }
    cpuStart = std::chrono::steady_clock::now();
    cpuTsUs = op_profile_us_since_epoch(cpuStart);
  }

  ~OpProfileScope() {
    // Single fenceless marker at the end of the op; no stream sync. Per-op
    // GPU duration = this marker minus the previous one (or minus our own
    // start marker when filtered), resolved at print.
    (void)hipEventRecord(op_profile_get_marker_event(ps, markerIndex), stream);
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - cpuStart)
                    .count();
    if (ps)
      op_profile_add_pending(ps, name, shape, markerIndex, ms, bytes, cpuTsUs,
                             startMarkerIndex);
  }

  OpProfileScope(const OpProfileScope &) = delete;
  OpProfileScope &operator=(const OpProfileScope &) = delete;
};

#define HIPDNN_EP_DETAIL_CONCAT_INNER(a, b) a##b
#define HIPDNN_EP_DETAIL_CONCAT(a, b) HIPDNN_EP_DETAIL_CONCAT_INNER(a, b)
#define OP_ROCTX_SCOPE(opname)                                                 \
  OpRoctxScope HIPDNN_EP_DETAIL_CONCAT(_opRoctxScope_, __LINE__)(opname)
#define OP_ROCTX_SCOPE_SHAPE(opname, shape_fn)                                 \
  OpRoctxScope HIPDNN_EP_DETAIL_CONCAT(_opRoctxScope_, __LINE__)(opname,       \
                                                                 shape_fn)
// Names the step whose kernel launches follow, within the enclosing operator
// range, until the next mark. `step` is the full name,
// hip_ep.op.<op>.<stage>.<step>, and must have static storage.
#define OP_ROCTX_MARK(step) hipdnn_ep_roctx_mark(step)

#define OP_PROFILE(opname, shape_fn, state_arg)                                \
  OP_PROFILE_BYTES(                                                            \
      opname, shape_fn, [] { return (int64_t)0; }, state_arg)

// Like OP_PROFILE but also records the op's data footprint (bytes moved) so the
// [PERF] table can report achieved GB/s and % of the memory roofline. bytes_fn
// is a callable returning int64_t, invoked only when profiling is active.
#define OP_PROFILE_BYTES(opname, shape_fn, bytes_fn, state_arg)                \
  OP_ROCTX_SCOPE_SHAPE(opname, shape_fn);                                      \
  std::optional<OpProfileScope> _opProf;                                       \
  if (hipdnn_ep_perf_enabled()) {                                              \
    auto *_ps = static_cast<OpProfileState *>(                                 \
        hipdnn_ep_state_get_op_profile(state_arg));                            \
    auto *_stream =                                                            \
        static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state_arg));       \
    if (_ps && _stream && op_profile_is_active(_ps) &&                         \
        op_profile_selected(opname)) {                                         \
      op_profile_ensure_epoch(_ps, _stream);                                   \
      int _mkIdx = op_profile_acquire_marker(_ps);                             \
      _opProf.emplace(_ps, opname, (shape_fn)(), _stream, _mkIdx,              \
                      (int64_t)(bytes_fn)());                                  \
    }                                                                          \
  }

#define OP_PROFILE_CPU(opname, state_arg)                                      \
  OP_ROCTX_SCOPE(opname);                                                      \
  OP_PROFILE_CPU_DETAIL(opname, state_arg)

// OP_PROFILE_CPU with a shape string (e.g. the byte count) appended to the
// ROCTx range; the [PERF] table keeps the bare op name.
#define OP_PROFILE_CPU_SHAPE(opname, shape_fn, state_arg)                      \
  OP_ROCTX_SCOPE_SHAPE(opname, shape_fn);                                      \
  OP_PROFILE_CPU_DETAIL(opname, state_arg)

#define OP_PROFILE_CPU_DETAIL(opname, state_arg)                               \
  std::optional<OpProfileCpuScope> _opProfCpu;                                 \
  if (hipdnn_ep_perf_enabled()) {                                              \
    auto *_ps = static_cast<OpProfileState *>(                                 \
        hipdnn_ep_state_get_op_profile(state_arg));                            \
    if (_ps && op_profile_selected(opname))                                    \
      _opProfCpu.emplace(_ps, opname);                                         \
  }
