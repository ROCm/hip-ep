/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The implementation_attrs of the attention tosa.custom op
// (TosaAttention.h): every setting survives encode and decode, the text of a
// setting is fixed, and decode refuses every text that encode does not write.

#include "hip/Conversion/HipToTosa/TosaAttention.h"

#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using mlir::hip::TosaAttentionAttrs;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const llvm::Twine &what) {
  ++g_checks;
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

bool sameBits(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }

bool equal(const TosaAttentionAttrs &a, const TosaAttentionAttrs &b) {
  return sameBits(a.scale, b.scale) && a.keyColumns == b.keyColumns &&
         a.causal == b.causal && a.factor == b.factor &&
         sameBits(a.factorScale, b.factorScale) && a.terms == b.terms &&
         a.lastValidKey == b.lastValidKey;
}

void testText() {
  TosaAttentionAttrs attrs;
  check(attrs.encode() == "v1;scale=1;keys=rows;causal=0;factor=none;"
                          "terms=none;last_valid_key=0",
        "the text of the default settings");
  check(attrs.numInputs() == 3, "the default settings have three inputs");

  attrs.scale = 0.125f;
  attrs.keyColumns = true;
  attrs.causal = true;
  attrs.factor = {1, 12, 1, 1};
  attrs.terms = {{2, 12, 49, 49}, {2, 4, 3, 49, 49}};
  attrs.lastValidKey = true;
  check(attrs.encode() == "v1;scale=0.125;keys=columns;causal=1;"
                          "factor=1x12x1x1;terms=2x12x49x49,2x4x3x49x49;"
                          "last_valid_key=1",
        "the text of every setting");
  check(attrs.numInputs() == 7, "factor, two terms and the last valid key");

  // A term with a fill value is flags that keep or drop a score.
  using Term = TosaAttentionAttrs::Term;
  TosaAttentionAttrs fills;
  fills.terms = {Term({2, 4, 8, 8}, -INFINITY, /*fillWhereSet=*/true),
                 Term({2, 4, 8, 8}),
                 Term({8, 8, 8}, -10000.0f, /*fillWhereSet=*/false),
                 Term({8, 8, 8}, -0x1p127f, /*fillWhereSet=*/true)};
  const std::string text = fills.encode();
  check(text == "v1;scale=1;keys=rows;causal=0;factor=none;"
                "terms=drop:-inf:2x4x8x8,2x4x8x8,keep:-1e+04:8x8x8,"
                "drop:-1.7014118e+38:8x8x8;last_valid_key=0",
        "the text of terms with a fill value: " + text);
  std::optional<TosaAttentionAttrs> decoded = TosaAttentionAttrs::decode(text);
  check(decoded && equal(*decoded, fills) && fills.numInputs() == 7,
        "terms with a fill value survive encode and decode");

  // A scalar behind the factor is written with it.
  TosaAttentionAttrs scaled;
  scaled.scale = 0.5f;
  scaled.factor = {2, 4, 1, 1};
  scaled.factorScale = 2.0f;
  const std::string scaledText = scaled.encode();
  check(scaledText == "v1;scale=0.5;keys=rows;causal=0;factor=2x4x1x1*2;"
                      "terms=none;last_valid_key=0",
        "the text of a scalar behind the factor: " + scaledText);
  decoded = TosaAttentionAttrs::decode(scaledText);
  check(decoded && equal(*decoded, scaled) &&
            sameBits(decoded->factorScale, 2.0f) && scaled.numInputs() == 4,
        "a scalar behind the factor survives encode and decode");
}

void testRoundTrips() {
  const float scales[] = {1.0f,
                          0.125f,
                          1.0f / std::sqrt(128.0f),
                          1.0f / std::sqrt(64.0f),
                          0.353553385f,
                          0.1f,
                          1.0f / 3.0f,
                          -2.5f,
                          0.0f,
                          -0.0f,
                          1e-30f,
                          3.0e38f,
                          std::numeric_limits<float>::max(),
                          std::numeric_limits<float>::min(),
                          std::numeric_limits<float>::denorm_min(),
                          std::nextafter(1.0f, 2.0f),
                          std::nextafter(0.125f, 0.0f),
                          16777216.0f,
                          123456789.0f};
  const std::vector<std::vector<TosaAttentionAttrs::ScoreShape>> termSets = {
      {}, {{8, 16, 16}}, {{2, 4, 16, 16}, {1, 2, 4, 16, 16}, {8, 16, 16}}};
  unsigned count = 0;
  bool allEqual = true;
  for (float scale : scales)
    for (bool keyColumns : {false, true})
      for (bool causal : {false, true})
        for (bool factor : {false, true})
          for (const auto &terms : termSets)
            for (bool lastValidKey : {false, true}) {
              TosaAttentionAttrs attrs;
              attrs.scale = scale;
              attrs.keyColumns = keyColumns;
              attrs.causal = causal;
              if (factor)
                attrs.factor = {2, 4, 1, 1};
              attrs.terms.assign(terms.begin(), terms.end());
              attrs.lastValidKey = lastValidKey;
              std::string text = attrs.encode();
              std::string error;
              std::optional<TosaAttentionAttrs> decoded =
                  TosaAttentionAttrs::decode(text, &error);
              bool same = decoded && equal(*decoded, attrs) &&
                          decoded->encode() == text;
              if (!same)
                llvm::errs() << "round trip of \"" << text
                             << "\" failed: " << error << "\n";
              allEqual &= same;
              ++count;
            }
  check(allEqual,
        llvm::Twine(count) + " settings survive encode and decode exactly");
}

void testRejects() {
  const std::string good = "v1;scale=0.125;keys=rows;causal=1;factor=none;"
                           "terms=2x4x8x8;last_valid_key=0";
  check(TosaAttentionAttrs::decode(good).has_value(), "the base text decodes");

  struct Reject {
    std::string text;
    const char *why;
  };
  const Reject rejects[] = {
      {"", "empty"},
      {"scale=0.125;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "no version"},
      {"v2;scale=0.125;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "another version"},
      {"V1;scale=0.125;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "version in capitals"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=none",
       "a missing field"},
      {good + ";", "a trailing separator"},
      {good + ";heads=2", "an unknown field"},
      {good + ";causal=1", "a repeated field"},
      {"v1;keys=rows;scale=0.125;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "fields out of order"},
      {"v1; scale=0.125;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "a space"},
      {"v1;scale:0.125;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "no equals sign"},
      {"v1;scale=;keys=rows;causal=1;factor=none;terms=none;last_valid_key=0",
       "an empty scale"},
      {"v1;scale=0.1250;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "a scale with a trailing zero"},
      {"v1;scale=1.25e-1;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "a scale in another notation"},
      {"v1;scale=+0.125;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "a scale with a plus sign"},
      {"v1;scale=0.12500000001;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "a scale with more digits than a float has"},
      {"v1;scale=inf;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "an infinite scale"},
      {"v1;scale=nan;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "a scale that is no number"},
      {"v1;scale=1e99;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "a scale beyond a float"},
      {"v1;scale=0x1p-3;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "a hexadecimal scale"},
      {"v1;scale=0.125;keys=cols;causal=1;factor=none;terms=none;"
       "last_valid_key=0",
       "an unknown key layout"},
      {"v1;scale=0.125;keys=rows;causal=true;factor=none;terms=none;"
       "last_valid_key=0",
       "a flag that is not 0 or 1"},
      {"v1;scale=0.125;keys=rows;causal=2;factor=none;terms=none;"
       "last_valid_key=0",
       "a flag of 2"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=;terms=none;last_valid_key=0",
       "an empty factor"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=2x0x8;terms=none;"
       "last_valid_key=0",
       "an extent of 0"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=2x-4x8;terms=none;"
       "last_valid_key=0",
       "a negative extent"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=2x04x8;terms=none;"
       "last_valid_key=0",
       "an extent with a leading zero"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=2x?x8;terms=none;"
       "last_valid_key=0",
       "a dynamic extent"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=2x4x;terms=none;"
       "last_valid_key=0",
       "a shape that ends in a separator"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=2,4,8;terms=none;"
       "last_valid_key=0",
       "a shape with commas"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=;last_valid_key=0",
       "an empty term list"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=2x4x8,;"
       "last_valid_key=0",
       "a term list that ends in a separator"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=none,2x4x8;"
       "last_valid_key=0",
       "none among the terms"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=2x4x8 ;"
       "last_valid_key=0",
       "a space in a shape"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=2x4x8*1;terms=none;"
       "last_valid_key=0",
       "a factor scale of 1, which is not written"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=2x4x8*0;terms=none;"
       "last_valid_key=0",
       "a factor scale of 0"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=2x4x8*;terms=none;"
       "last_valid_key=0",
       "a factor scale without a number"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none*2;terms=none;"
       "last_valid_key=0",
       "a factor scale without a factor"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=keep:inf:2x4x8;"
       "last_valid_key=0",
       "a fill value of +inf"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=keep:nan:2x4x8;"
       "last_valid_key=0",
       "a fill value of NaN"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=keep:-1.0:2x4x8;"
       "last_valid_key=0",
       "a second spelling of a fill value"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=keep:2x4x8;"
       "last_valid_key=0",
       "flags without a fill value"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=fill:-1:2x4x8;"
       "last_valid_key=0",
       "a term that neither keeps nor drops"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=drop:-inf:;"
       "last_valid_key=0",
       "flags without a shape"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=",
       "an empty flag"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid=0",
       "a misspelled field name"},
      {"v1;scale=0.125;keys=rows;causal=1;factor=none;terms=none;"
       "last_valid_key=0\n",
       "a trailing newline"},
  };
  for (const Reject &reject : rejects) {
    std::string error;
    bool refused = !TosaAttentionAttrs::decode(reject.text, &error);
    check(refused && !error.empty(),
          llvm::Twine("refuses ") + reject.why +
              (refused ? " (" + error + ")" : std::string()));
  }
}

} // namespace

int main() {
  testText();
  testRoundTrips();
  testRejects();
  if (g_failures) {
    llvm::errs() << g_failures << " of " << g_checks << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "tosa attention attrs passed (" << g_checks << " checks)\n";
  return 0;
}
