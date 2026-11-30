/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "tensor_dump_io.h"

#include "hip/env.h"

#include <cstdio>
#include <mutex>

namespace hipdnn_ep::tensor_dump {
namespace {

// Each snapshot takes a unique sequence number in this process, so file names
// stay unique across the threads of one session. Multi-process runs must use
// separate directories.
std::mutex gIoMutex;
int64_t gSequence = 0;

// File-name and manifest fields: anything outside [A-Za-z0-9_-] becomes '_'
// so a name cannot escape the directory or break the tab-separated manifest.
std::string sanitize(const std::string &text, size_t maxLen) {
  std::string out = text.empty() ? std::string("UNKNOWN") : text;
  for (char &c : out) {
    bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '_' || c == '-';
    if (!keep)
      c = '_';
  }
  if (out.size() > maxLen)
    out.resize(maxLen);
  return out;
}

// Manifest values keep their text but lose tabs and newlines.
std::string manifestField(const std::string &text) {
  std::string out = text.empty() ? std::string("UNKNOWN") : text;
  for (char &c : out)
    if (c == '\t' || c == '\r' || c == '\n')
      c = '_';
  return out;
}

std::string joinDims(const std::vector<int64_t> &dims) {
  std::string out;
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i)
      out += ',';
    out += std::to_string(dims[i]);
  }
  return out;
}

} // namespace

std::string directory() {
  char buf[4096];
  unsigned long n = hipdnn_ep::read_env("HIP_EP_TENSOR_DUMP_DIR", buf,
                                        sizeof(buf));
  return n ? std::string(buf, n) : std::string();
}

bool spanBytes(int64_t rank, const int64_t *shape, const int64_t *strides,
               int64_t elemBytes, size_t &out) {
  out = 0;
  if (rank == 0) {
    out = static_cast<size_t>(elemBytes);
    return true;
  }
  int64_t lastElement = 0;
  for (int64_t d = 0; d < rank; ++d) {
    if (shape[d] == 0) {
      out = 0;
      return true;
    }
    if (strides[d] < 0)
      return false;
    lastElement += (shape[d] - 1) * strides[d];
  }
  out = static_cast<size_t>(lastElement + 1) * static_cast<size_t>(elemBytes);
  return true;
}

int64_t elementCount(int64_t rank, const int64_t *shape) {
  int64_t total = 1;
  for (int64_t d = 0; d < rank; ++d)
    total *= shape[d];
  return total;
}

void gather(const unsigned char *span, int64_t rank, const int64_t *shape,
            const int64_t *strides, int64_t elemBytes, unsigned char *out) {
  const int64_t total = elementCount(rank, shape);
  std::vector<int64_t> index(static_cast<size_t>(rank), 0);
  for (int64_t n = 0; n < total; ++n) {
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; ++d)
      offset += index[d] * strides[d];
    const unsigned char *src = span + offset * elemBytes;
    for (int64_t b = 0; b < elemBytes; ++b)
      out[n * elemBytes + b] = src[b];
    // Advance the row-major multi-index, last dimension fastest.
    for (int64_t d = rank - 1; d >= 0; --d) {
      if (++index[d] < shape[d])
        break;
      index[d] = 0;
    }
  }
}

int write(const Snapshot &snap, const unsigned char *bytes, size_t nbytes) {
  std::string dir = directory();
  if (dir.empty())
    return 0;

  std::lock_guard<std::mutex> lock(gIoMutex);
  const int64_t sequence = gSequence++;

  char name[512];
  std::snprintf(name, sizeof(name), "%010lld_%s_%s_%s_%lld.bin",
                static_cast<long long>(sequence),
                sanitize(snap.kernelKind, 16).c_str(),
                sanitize(snap.kernelId, 96).c_str(),
                sanitize(snap.stage, 16).c_str(),
                static_cast<long long>(snap.tensorIndex));
  std::string binPath = dir + "/" + name;

  FILE *bin = std::fopen(binPath.c_str(), "wb");
  if (!bin)
    return -5;
  size_t written = nbytes ? std::fwrite(bytes, 1, nbytes, bin) : 0;
  bool binOk = written == nbytes && std::fclose(bin) == 0;
  if (!binOk)
    return -6;

  std::string manifestPath = dir + "/tensors.tsv";
  FILE *tsv = std::fopen(manifestPath.c_str(), "a+b");
  if (!tsv)
    return -7;
  std::fseek(tsv, 0, SEEK_END);
  if (std::ftell(tsv) == 0)
    std::fputs("sequence\tkernel_kind\tkernel_id\tstage\tindex\tdtype\tdims"
               "\tbytes\tfile\tonnx_name\tprovenance\n",
               tsv);
  std::string row = std::to_string(sequence) + '\t' +
                    manifestField(snap.kernelKind) + '\t' +
                    manifestField(snap.kernelId) + '\t' +
                    manifestField(snap.stage) + '\t' +
                    std::to_string(snap.tensorIndex) + '\t' +
                    manifestField(snap.dtype) + '\t' +
                    manifestField(joinDims(snap.dims)) + '\t' +
                    std::to_string(nbytes) + '\t' + name + '\t' +
                    manifestField(snap.onnxName) + '\t' +
                    manifestField(snap.provenance) + '\n';
  bool tsvOk = std::fputs(row.c_str(), tsv) >= 0;
  if (std::fclose(tsv) != 0 || !tsvOk)
    return -8;
  return 0;
}

} // namespace hipdnn_ep::tensor_dump
