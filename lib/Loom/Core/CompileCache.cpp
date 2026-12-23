/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "CompileCache.h"

#include "Utf8Path.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <mutex>
#include <tuple>

using namespace llvm;
namespace fs = std::filesystem;

namespace mlir::hip::loom {
namespace {

constexpr StringLiteral magic = "LOOMRO01";
constexpr size_t keySize = 64;
constexpr size_t digestSize = 32;
constexpr size_t digestOffset = magic.size() + keySize;
constexpr size_t headerSize = digestOffset + digestSize;
using SectionLength = std::array<char, sizeof(uint64_t)>;

bool isKey(StringRef key) {
  return key.size() == keySize &&
         llvm::all_of(key, [](char digit) { return llvm::isHexDigit(digit); });
}

fs::path entryPath(const fs::path &directory, StringRef key) {
  return directory / (key.str() + ".bin");
}

/// Serialized by the caller: remove abandoned temporary files and make room
/// for one new entry. Oldest publication first, filename as the tie breaker.
bool makeRoom(const fs::path &directory, uint64_t limit, uint64_t bytes) {
  struct Entry {
    fs::path path;
    uint64_t size;
    fs::file_time_type time;
  };
  std::vector<Entry> entries;
  uint64_t used = 0;
  std::error_code ec;
  fs::directory_iterator it(directory, ec), end;
  for (; it != end && !ec; it.increment(ec)) {
    const fs::path path = it->path();
    std::string name = utf8(path.filename());
    if (StringRef(name).starts_with(".tmp-")) {
      fs::remove(path, ec);
      continue;
    }
    if (path.extension() != ".bin" || !isKey(utf8(path.stem())))
      continue;
    if (!fs::is_regular_file(it->symlink_status(ec)))
      continue;
    uint64_t entrySize = it->file_size(ec);
    if (ec || entrySize > UINT64_MAX - used)
      return false;
    auto stamp = it->last_write_time(ec);
    if (ec)
      return false;
    used += entrySize;
    entries.push_back({path, entrySize, stamp});
  }
  if (ec)
    return false;
  llvm::sort(entries, [](const Entry &a, const Entry &b) {
    return std::tie(a.time, a.path) < std::tie(b.time, b.path);
  });
  for (const Entry &entry : entries) {
    if (used <= limit - bytes)
      break;
    if (fs::remove(entry.path, ec))
      used -= entry.size;
  }
  return used <= limit - bytes;
}

} // namespace

CompileCache::CompileCache(StringRef boardDirectory, uint64_t capacity)
    : directory(pathFromUtf8(boardDirectory) / "loom-cache" / "v1"),
      capacity(capacity) {}

std::optional<CompileCache> CompileCache::open(StringRef boardDirectory,
                                               uint64_t capacity) {
  if (boardDirectory.empty() ||
      sys::Process::GetEnv("HIP_EP_LOOM_COMPILE_CACHE") == "0")
    return std::nullopt;
  return CompileCache(boardDirectory, capacity);
}

bool CompileCache::lookup(
    StringRef key, function_ref<bool(RecipeOutputs &&)> acceptPayload) const {
  if (!isKey(key))
    return false;
  auto path = entryPath(directory, key);
  std::error_code ec;
  if (!fs::is_regular_file(fs::symlink_status(path, ec)))
    return false;
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto size = input.tellg();
  if (!input || size <= static_cast<std::streamoff>(headerSize) ||
      static_cast<uint64_t>(size) > capacity)
    return false;
  std::array<char, headerSize> header;
  input.seekg(0);
  if (!input.read(header.data(), header.size()) ||
      StringRef(header.data(), magic.size()) != magic ||
      StringRef(header.data() + magic.size(), keySize) != key)
    return false;

  SHA256 digest;
  RecipeOutputs outputs;
  uint64_t remaining = static_cast<uint64_t>(size) - headerSize;
  auto readSection = [&]() -> std::optional<std::string> {
    SectionLength length;
    if (remaining < length.size() || !input.read(length.data(), length.size()))
      return std::nullopt;
    remaining -= length.size();
    const uint64_t bytes = support::endian::read64le(length.data());
    if (bytes > remaining || bytes > SIZE_MAX)
      return std::nullopt;
    std::string section(static_cast<size_t>(bytes), '\0');
    if (!input.read(section.data(), section.size()))
      return std::nullopt;
    digest.update(StringRef(length.data(), length.size()));
    digest.update(section);
    remaining -= bytes;
    return section;
  };
  while (remaining != 0) {
    auto name = readSection();
    auto content = readSection();
    if (!name || name->empty() || !content ||
        !outputs.files.try_emplace(std::move(*name), std::move(*content))
             .second)
      return false;
  }
  const auto hash = digest.final();
  return std::memcmp(hash.data(), header.data() + digestOffset, hash.size()) ==
             0 &&
         acceptPayload(std::move(outputs));
}

void CompileCache::publish(ArrayRef<Publication> batch) const {
  if (batch.empty())
    return;

  // Some filesystem locks are per process. Both locks share a wait budget.
  using namespace std::chrono;
  const auto deadline = steady_clock::now() + seconds(5);
  static std::timed_mutex publishers;
  std::unique_lock<std::timed_mutex> guard(publishers, std::defer_lock);
  if (!guard.try_lock_until(deadline))
    return;
  if (sys::fs::create_directory(utf8(directory.parent_path()), true,
                                sys::fs::owner_all) ||
      sys::fs::create_directory(utf8(directory), true, sys::fs::owner_all))
    return;
  int lockFd;
  if (sys::fs::openFileForReadWrite(utf8(directory / ".publish.lock"), lockFd,
                                    sys::fs::CD_OpenAlways, sys::fs::OF_None,
                                    0600))
    return;
  raw_fd_ostream lockFile(lockFd, /*shouldClose=*/true);
  auto remaining = duration_cast<milliseconds>(deadline - steady_clock::now());
  if (remaining.count() <= 0 || sys::fs::tryLockFile(lockFd, remaining))
    return;
  auto unlock = scope_exit([&] { sys::fs::unlockFile(lockFd); });
  for (const auto &entry : batch)
    publishOne(entry);
}

void CompileCache::publishOne(const Publication &entry) const {
  if (!isKey(entry.key) || entry.outputs.files.empty() || headerSize > capacity)
    return;
  uint64_t bytes = headerSize;
  SHA256 digest;
  auto sectionFits = [&](StringRef section) {
    SectionLength length;
    if (capacity - bytes < length.size() ||
        section.size() > capacity - bytes - length.size())
      return false;
    bytes += length.size() + section.size();
    support::endian::write64le(length.data(), section.size());
    digest.update(StringRef(length.data(), length.size()));
    digest.update(section);
    return true;
  };
  for (const auto &[name, content] : entry.outputs.files)
    if (name.empty() || !sectionFits(name) || !sectionFits(content))
      return;
  if (lookup(
          entry.key,
          [&](RecipeOutputs &&outputs) { return entry.validate(outputs); }) ||
      !makeRoom(directory, capacity, bytes))
    return;

  int fd;
  SmallString<128> temporary;
  if (sys::fs::createUniqueFile(utf8(directory / ".tmp-%%%%%%%%%%%%%%%%"), fd,
                                temporary, sys::fs::OF_None, 0600))
    return;
  auto removeTemp = scope_exit([&] { sys::fs::remove(temporary); });
  raw_fd_ostream output(fd, /*shouldClose=*/true);
  const auto hash = digest.final();
  output << magic << entry.key
         << StringRef(reinterpret_cast<const char *>(hash.data()), hash.size());
  auto writeSection = [&](StringRef section) {
    SectionLength length;
    support::endian::write64le(length.data(), section.size());
    output << StringRef(length.data(), length.size()) << section;
  };
  for (const auto &[name, content] : entry.outputs.files) {
    writeSection(name);
    writeSection(content);
  }
  output.close();
  if (output.has_error()) {
    output.clear_error();
    return;
  }
  sys::fs::rename(temporary, utf8(entryPath(directory, entry.key)));
}

} // namespace mlir::hip::loom
