/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Host-only reference packet producer for the fp16 GEMM leaf. It builds the
 * leaf's inputs and FP32 CPU reference (gemm_reference.h) on any host and
 * writes the packets test_gemm reads with HIPDNN_UT_GEMM_REFERENCE=read:<dir>.
 * No HIP runtime or GPU is used.
 *
 *   reference_producer <dir> --m 1 --n 512 --k 2048 [--ta 0 --tb 0 ...]
 *   reference_producer <dir> --cases <file>   (one set of flags per line)
 *
 * Flags and defaults are test_gemm's custom-case flags (README.md).
 */
#include "gemm_reference.h"

#include <fstream>

namespace {

constexpr const char* kLeafName = "Xfp16_Wfp16_Yfp16";
using Half = _Float16;

Half toHalf(float v) { return static_cast<Half>(v); }
float fromHalf(Half v) { return static_cast<float>(v); }

Case parseCase(const std::vector<std::string>& args) {
  Case custom{128, 512, 256, 0, 1, 1, -1, 1.0f, 0.0f, "custom"};
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string& flag = args[i];
    int* integer = nullptr;
    int64_t* stride = nullptr;
    float* scale = nullptr;
    if (flag == "--m") integer = &custom.m;
    else if (flag == "--n") integer = &custom.n;
    else if (flag == "--k") integer = &custom.k;
    else if (flag == "--ta") integer = &custom.ta;
    else if (flag == "--tb") integer = &custom.tb;
    else if (flag == "--batch") integer = &custom.batches;
    else if (flag == "--a-group") integer = &custom.a_group;
    else if (flag == "--b-group") integer = &custom.b_group;
    else if (flag == "--crows") integer = &custom.c0;
    else if (flag == "--ccols") integer = &custom.c1;
    else if (flag == "--stride-a") stride = &custom.sa;
    else if (flag == "--stride-b") stride = &custom.sb;
    else if (flag == "--stride-c") stride = &custom.sc;
    else if (flag == "--stride-y") stride = &custom.sy;
    else if (flag == "--alpha") scale = &custom.alpha;
    else if (flag == "--beta") scale = &custom.beta;
    else throw std::invalid_argument("unknown flag " + flag);
    if (++i == args.size()) throw std::invalid_argument("missing value for " + flag);
    size_t used = 0;
    const std::string& value = args[i];
    if (integer) *integer = std::stoi(value, &used);
    else if (stride) *stride = std::stoll(value, &used);
    else *scale = std::stof(value, &used);
    if (used != value.size()) throw std::invalid_argument("bad value for " + flag);
  }
  return custom;
}

void produce(const std::string& dir, const Case& raw) {
  const Case t = normalizedCase(raw);
  const size_t ac = std::max<size_t>(1, operandCount(t.batches, t.a_group, t.sa, uint64_t(t.m) * t.k, sizeof(Half)));
  const size_t bc = std::max<size_t>(1, operandCount(t.batches, t.b_group, t.sb, uint64_t(t.n) * t.k, sizeof(Half)));
  const size_t cc = t.beta == 0 ? 0 : operandCount(t.batches, 1, t.sc, uint64_t(t.c0) * t.c1, sizeof(Half));
  const size_t yc = operandCount(t.batches, 1, t.sy, uint64_t(t.m) * t.n, sizeof(Half));
  std::vector<float> af(ac), bf(bc), cf(cc), reference(yc, -123.5f);
  std::vector<Half> a(ac), b(bc), c(cc);
  generateInputs(t, a, b, c, &af, &bf, &cf, toHalf, fromHalf, toHalf, fromHalf);
  cpuReference(af, bf, cf, reference, t);
  const std::string path = packetPath(dir, kLeafName, t);
  writePacket(path, packetHeader(kLeafName, t, ac, bc, cc, yc, inputDigest(a, b, c)), reference);
  std::printf("REFERENCE_PACKET %s\n", path.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  static_assert(sizeof(Half) == 2, "fp16 storage");
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <dir> (--cases <file> | <case flags>)\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  try {
    if (std::string(argv[2]) == "--cases") {
      if (argc != 4) return 2;
      std::ifstream in(argv[3]);
      if (!in) throw std::runtime_error(std::string("cannot read ") + argv[3]);
      std::string line;
      int count = 0;
      while (std::getline(in, line)) {
        std::istringstream words(line);
        std::vector<std::string> args;
        for (std::string w; words >> w;) args.push_back(w);
        if (args.empty() || args[0][0] == '#') continue;
        produce(dir, parseCase(args));
        ++count;
      }
      std::printf("REFERENCE_PACKETS %d\n", count);
    } else {
      produce(dir, parseCase(std::vector<std::string>(argv + 2, argv + argc)));
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "reference_producer: %s\n", error.what());
    return 1;
  }
  return 0;
}
