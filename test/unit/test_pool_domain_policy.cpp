/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "pool_domain_policy.h"

#include "google/protobuf/util/json_util.h"

#include <cstdio>
#include <string>

using mlir_compilation::matchesPoolDomainPolicy;
using mlir_metadata::Metadata;

int main() {
  Metadata legacy;
  if (!google::protobuf::util::JsonStringToMessage(
           R"({"artifactFormat":"LLVM_IR"})", &legacy)
           .ok() ||
      matchesPoolDomainPolicy(legacy, false) ||
      matchesPoolDomainPolicy(legacy, true)) {
    std::fprintf(stderr, "Expected rejection of legacy EPContext metadata\n");
    return 1;
  }

  // The EP stores JSON, where an implicit proto3 false is normally omitted.
  for (bool disabled : {false, true}) {
    Metadata source, loaded;
    source.set_pool_domain_resolution_disabled(disabled);
    std::string json;
    if (!google::protobuf::util::MessageToJsonString(source, &json).ok() ||
        !google::protobuf::util::JsonStringToMessage(json, &loaded).ok() ||
        !matchesPoolDomainPolicy(loaded, disabled) ||
        matchesPoolDomainPolicy(loaded, !disabled)) {
      std::fprintf(stderr, "Wrong pool policy after round trip: %s\n",
                   json.c_str());
      return 1;
    }
  }
  return 0;
}
