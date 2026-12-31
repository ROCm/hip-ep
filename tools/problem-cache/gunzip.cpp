/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "gunzip.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>

namespace mlir::hip {
namespace {

constexpr int kMaxCodeBits = 15;
constexpr int kFastBits = 9;
constexpr int kLiteralCodes = 288;
constexpr int kDistanceCodes = 30;

// Reads bits from the low end of each byte. Reading past the end sets
// `overrun` and yields zeros, so the callers check it once per symbol.
struct BitReader {
  const uint8_t *data;
  size_t size;
  size_t position = 0;
  uint32_t buffer = 0;
  int available = 0;
  bool overrun = false;

  // Buffers at least \p count bits, or all that are left.
  void fill(int count) {
    while (available < count && position < size) {
      buffer |= uint32_t(data[position++]) << available;
      available += 8;
    }
  }

  uint32_t bits(int count) {
    fill(count);
    if (available < count) {
      overrun = true;
      return 0;
    }
    const uint32_t value = buffer & ((1u << count) - 1);
    buffer >>= count;
    available -= count;
    return value;
  }

  // Drops the rest of the current byte and gives back whole buffered bytes.
  void alignToByte() {
    position -= available / 8;
    buffer = 0;
    available = 0;
  }
};

// A canonical Huffman code: how many codes each length has, and the symbols
// ordered by code.
struct HuffmanCode {
  std::array<uint16_t, kMaxCodeBits + 1> count{};
  std::array<uint16_t, kLiteralCodes> symbol{};
  // For the next kFastBits input bits: symbol << 4 | length, or 0 when the code
  // is longer or not in the table.
  std::array<uint16_t, 1 << kFastBits> fast{};

  // False when the lengths describe more codes than fit, or fewer. A code with
  // at most one symbol may be incomplete: RFC 1951 allows that for distances.
  bool build(const uint8_t *lengths, int symbols) {
    count.fill(0);
    for (int i = 0; i < symbols; ++i)
      ++count[lengths[i]];
    const int used = symbols - count[0];
    count[0] = 0;
    int left = 1;
    std::array<uint16_t, kMaxCodeBits + 2> offset{};
    for (int length = 1; length <= kMaxCodeBits; ++length) {
      left = 2 * left - count[length];
      if (left < 0)
        return false;
      offset[length + 1] = uint16_t(offset[length] + count[length]);
    }
    for (int i = 0; i < symbols; ++i)
      if (lengths[i] != 0)
        symbol[offset[lengths[i]]++] = uint16_t(i);
    // Codes arrive with their first bit lowest, so the index is reversed.
    fast.fill(0);
    int code = 0, index = 0;
    for (int length = 1; length <= kFastBits; ++length, code <<= 1)
      for (int i = 0; i < count[length]; ++i, ++code, ++index) {
        int reversed = 0;
        for (int bit = 0; bit < length; ++bit)
          reversed |= ((code >> bit) & 1) << (length - 1 - bit);
        for (; reversed < (1 << kFastBits); reversed += 1 << length)
          fast[reversed] = uint16_t(symbol[index] << 4 | length);
      }
    return left == 0 || used <= 1;
  }

  // The next symbol, or -1 for a code that is not in the table.
  int decode(BitReader &in) const {
    in.fill(kFastBits);
    if (const int entry = fast[in.buffer & ((1 << kFastBits) - 1)];
        entry != 0 && (entry & 15) <= in.available) {
      in.bits(entry & 15);
      return entry >> 4;
    }
    int code = 0, first = 0, index = 0;
    for (int length = 1; length <= kMaxCodeBits; ++length) {
      code |= int(in.bits(1));
      if (in.overrun)
        return -1;
      if (code - first < count[length])
        return symbol[index + code - first];
      index += count[length];
      first = (first + count[length]) << 1;
      code <<= 1;
    }
    return -1;
  }
};

// The output buffer. It is sized from the gzip trailer up front.
struct Output {
  uint8_t *data;
  size_t capacity;
  size_t size = 0;
};

bool inflateStored(BitReader &in, Output &out) {
  in.alignToByte();
  if (in.size - in.position < 4)
    return false;
  const uint8_t *header = in.data + in.position;
  const size_t length = header[0] | size_t(header[1]) << 8;
  const size_t inverted = header[2] | size_t(header[3]) << 8;
  in.position += 4;
  if ((length ^ inverted) != 0xffff || in.size - in.position < length ||
      out.capacity - out.size < length)
    return false;
  std::copy_n(in.data + in.position, length, out.data + out.size);
  out.size += length;
  in.position += length;
  return true;
}

bool inflateCodes(BitReader &in, const HuffmanCode &literals,
                  const HuffmanCode &distances, Output &out) {
  static constexpr uint16_t lengthBase[] = {
      3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
      31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  static constexpr uint8_t lengthBits[] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1,
                                           1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
                                           4, 4, 4, 4, 5, 5, 5, 5, 0};
  static constexpr uint16_t distanceBase[] = {
      1,    2,    3,    4,    5,    7,    9,    13,    17,    25,
      33,   49,   65,   97,   129,  193,  257,  385,   513,   769,
      1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
  static constexpr uint8_t distanceBits[] = {
      0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
      6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
  while (true) {
    int symbol = literals.decode(in);
    if (symbol < 0)
      return false;
    if (symbol == 256)
      return true;
    if (symbol < 256) {
      if (out.size == out.capacity)
        return false;
      out.data[out.size++] = uint8_t(symbol);
      continue;
    }
    symbol -= 257;
    if (symbol >= int(std::size(lengthBase)))
      return false;
    const size_t length = lengthBase[symbol] + in.bits(lengthBits[symbol]);
    symbol = distances.decode(in);
    if (symbol < 0 || symbol >= kDistanceCodes)
      return false;
    const size_t distance =
        distanceBase[symbol] + in.bits(distanceBits[symbol]);
    if (in.overrun || distance > out.size || out.capacity - out.size < length)
      return false;
    uint8_t *to = out.data + out.size;
    const uint8_t *from = to - distance;
    // A match may overlap the bytes it produces; then it goes byte by byte.
    if (distance >= length)
      std::memcpy(to, from, length);
    else
      for (size_t i = 0; i < length; ++i)
        to[i] = from[i];
    out.size += length;
  }
}

bool readDynamicCodes(BitReader &in, HuffmanCode &literals,
                      HuffmanCode &distances) {
  static constexpr uint8_t order[] = {16, 17, 18, 0, 8,  7, 9,  6, 10, 5,
                                      11, 4,  12, 3, 13, 2, 14, 1, 15};
  const int literalCount = int(in.bits(5)) + 257;
  const int distanceCount = int(in.bits(5)) + 1;
  const int lengthCount = int(in.bits(4)) + 4;
  if (literalCount > 286 || distanceCount > kDistanceCodes)
    return false;
  std::array<uint8_t, kLiteralCodes + kDistanceCodes> lengths{};
  for (int i = 0; i < lengthCount; ++i)
    lengths[order[i]] = uint8_t(in.bits(3));
  HuffmanCode lengthCode;
  if (in.overrun || !lengthCode.build(lengths.data(), 19))
    return false;
  lengths.fill(0);
  for (int i = 0; i < literalCount + distanceCount;) {
    const int symbol = lengthCode.decode(in);
    if (symbol < 0)
      return false;
    if (symbol < 16) {
      lengths[i++] = uint8_t(symbol);
      continue;
    }
    if (symbol == 16 && i == 0)
      return false;
    const uint8_t value = symbol == 16 ? lengths[i - 1] : 0;
    int repeat = symbol == 16   ? 3 + int(in.bits(2))
                 : symbol == 17 ? 3 + int(in.bits(3))
                                : 11 + int(in.bits(7));
    if (in.overrun || i + repeat > literalCount + distanceCount)
      return false;
    while (repeat-- > 0)
      lengths[i++] = value;
  }
  // Without the end-of-block code the block could not end.
  return lengths[256] != 0 && literals.build(lengths.data(), literalCount) &&
         distances.build(lengths.data() + literalCount, distanceCount);
}

void fixedCodes(HuffmanCode &literals, HuffmanCode &distances) {
  std::array<uint8_t, kLiteralCodes> lengths{};
  for (int i = 0; i < kLiteralCodes; ++i)
    lengths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
  literals.build(lengths.data(), kLiteralCodes);
  // 30 of the 32 five-bit codes exist, so the code is incomplete by design.
  lengths.fill(5);
  distances.build(lengths.data(), kDistanceCodes);
}

bool inflate(BitReader &in, Output &out) {
  while (true) {
    const bool last = in.bits(1) != 0;
    const uint32_t type = in.bits(2);
    if (in.overrun)
      return false;
    if (type == 0) {
      if (!inflateStored(in, out))
        return false;
    } else {
      HuffmanCode literals, distances;
      if (type == 1)
        fixedCodes(literals, distances);
      else if (type != 2 || !readDynamicCodes(in, literals, distances))
        return false;
      if (!inflateCodes(in, literals, distances, out))
        return false;
    }
    if (last)
      return true;
  }
}

uint32_t crc32(const std::vector<uint8_t> &bytes) {
  std::array<uint32_t, 256> table{};
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t value = i;
    for (int bit = 0; bit < 8; ++bit)
      value = (value >> 1) ^ ((value & 1) ? 0xedb88320u : 0);
    table[i] = value;
  }
  uint32_t crc = 0xffffffffu;
  for (uint8_t byte : bytes)
    crc = table[(crc ^ byte) & 0xff] ^ (crc >> 8);
  return ~crc;
}

uint32_t readU32(const uint8_t *bytes) {
  return uint32_t(bytes[0]) | uint32_t(bytes[1]) << 8 |
         uint32_t(bytes[2]) << 16 | uint32_t(bytes[3]) << 24;
}

// Offset of the deflate stream, or 0 when the header is not a gzip header.
size_t gzipHeaderSize(const uint8_t *data, size_t size) {
  constexpr uint8_t headerCrc = 2, extra = 4, name = 8, comment = 16;
  if (size < 10 || data[0] != 0x1f || data[1] != 0x8b || data[2] != 8 ||
      (data[3] & 0xe0) != 0)
    return 0;
  const uint8_t flags = data[3];
  size_t position = 10;
  if (flags & extra) {
    if (size - position < 2)
      return 0;
    const size_t length = data[position] | size_t(data[position + 1]) << 8;
    position += 2;
    if (size - position < length)
      return 0;
    position += length;
  }
  for (uint8_t field : {name, comment}) {
    if (!(flags & field))
      continue;
    while (position < size && data[position] != 0)
      ++position;
    if (position == size)
      return 0;
    ++position;
  }
  if (flags & headerCrc) {
    if (size - position < 2)
      return 0;
    position += 2;
  }
  return position;
}

} // namespace

bool gunzip(const uint8_t *data, size_t size, size_t maxOutput,
            std::vector<uint8_t> &output, std::string &error) {
  output.clear();
  const auto fail = [&](const char *message) {
    output.clear();
    error = message;
    return false;
  };
  const size_t header = data == nullptr ? 0 : gzipHeaderSize(data, size);
  if (header == 0)
    return fail("not a gzip stream");
  constexpr size_t trailer = 8;
  if (size - header < trailer)
    return fail("gzip stream is truncated");
  // The trailer says how much to expect, so nothing is written past it.
  const uint32_t length = readU32(data + size - 4);
  if (length > maxOutput)
    return fail("gzip stream unpacks to more than the limit");
  output.resize(length);
  Output out{output.data(), output.size()};
  BitReader in{data + header, size - header - trailer};
  if (!inflate(in, out))
    return fail("gzip stream is damaged");
  in.alignToByte();
  if (in.position != in.size)
    return fail("gzip stream has trailing data");
  if (out.size != length || crc32(output) != readU32(data + size - 8))
    return fail("gzip checksum does not match");
  return true;
}

} // namespace mlir::hip
