/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "CompileCache.h"
#include "OperatorProvider.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Errno.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <chrono>
#include <filesystem>
#include <fstream>

using namespace llvm;
using namespace mlir::hip::loom;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

namespace {

const RecipeOutputs fixture{
    {{"prepared.json", "{}"}, {"unit.hsaco", std::string("a\0b", 3)}}};

std::string keyFor(StringRef name) {
  RecipeInvocation recipe;
  recipe.rootRecipe = name.str();
  return recipe.digest("package", "gfx1151", {});
}

bool accept(const RecipeOutputs &outputs) {
  return outputs.files == fixture.files;
}

bool cacheEntries(const fs::path &board) {
  auto cache = CompileCache::open(board.string(), 175);
  if (!cache)
    return false;
  const std::string key = keyFor("one"), other = keyFor("two");
  auto hit = [&](StringRef candidate) {
    return cache->lookup(candidate, accept);
  };
  if (hit(key))
    return false;
  cache->publish({{key, fixture, accept}});
  if (!hit(key) || cache->lookup(key, [](const auto &) { return false; }))
    return false;

  const auto directory = board / "loom-cache" / "v1";
  const auto path = directory / (key + ".bin");
  for (const std::streamoff offset : {0, 72, 112}) {
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    file.seekg(offset);
    char byte;
    if (!file.get(byte))
      return false;
    file.seekp(offset);
    file.put(static_cast<char>(byte ^ 1));
    file.close();
    if (hit(key))
      return false;
    cache->publish({{key, fixture, accept}});
    if (!hit(key))
      return false;
  }
  fs::resize_file(path, 14);
  if (hit(key))
    return false;
  cache->publish({{key, fixture, accept}});
  if (!hit(key))
    return false;

  const auto older = fs::file_time_type::clock::now() - 10s;
  fs::last_write_time(path, older);
  const auto published = fs::last_write_time(path);
  if (!hit(key) || fs::last_write_time(path) != published)
    return false;
  cache->publish({{key, fixture, accept}});
  if (fs::last_write_time(path) != published)
    return false;
  cache->publish({{other, fixture, accept}});
  return !hit(key) && hit(other);
}

bool warmSession(const fs::path &board) {
  fs::create_directory(board);
  RecipeInvocation recipe;
  recipe.rootRecipe = "main.loom";
  {
    CompileSession cold({}, {"gfx1151", 40}, 2, board.string());
    auto [work, inserted] = cold.internRecipe("/package", "package", recipe);
    if (!inserted || !cold.schedule(work) || cold.schedule(work))
      return false;
    cold.stage(work, fixture, accept);
    cold.publish();
  }
  CompileSession warm({}, {"gfx1151", 40}, 2, board.string());
  auto [work, inserted] = warm.internRecipe("/relocated", "package", recipe);
  SmallVector<CompileProduct *> pending;
  if (!warm.lookup(work, accept) && warm.schedule(work))
    pending.push_back(work);
  if (!inserted || !pending.empty())
    return false;
  size_t failedIndex = 0;
  if (auto error = warm.getScheduler().run(pending, failedIndex)) {
    consumeError(std::move(error));
    return false;
  }
  return !warm.getScheduler().hasWorkerPool();
}

#ifndef _WIN32
bool heldLock(const fs::path &board) {
  auto cache = CompileCache::open(board.string());
  if (!cache)
    return false;
  auto directory = board / "loom-cache" / "v1";
  fs::create_directories(directory);
  int fd;
  if (sys::fs::openFileForReadWrite((directory / ".publish.lock").string(), fd,
                                    sys::fs::CD_OpenAlways, sys::fs::OF_None,
                                    0600))
    return false;
  raw_fd_ostream lockFile(fd, /*shouldClose=*/true);
  if (sys::fs::tryLockFile(fd))
    return false;
  const auto release = scope_exit([&] { sys::fs::unlockFile(fd); });

  const pid_t child = ::fork();
  if (child < 0)
    return false;
  if (child == 0) {
    const CompileCache::Publication batch[] = {
        {keyFor("one"), fixture, accept}, {keyFor("two"), fixture, accept}};
    const auto start = std::chrono::steady_clock::now();
    cache->publish(batch);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    ::_exit(elapsed >= 4500ms && elapsed < 9s ? 0 : 1);
  }
  int status;
  if (sys::RetryAfterSignal(-1, ::waitpid, child, &status, 0) != child ||
      !WIFEXITED(status) || WEXITSTATUS(status) != 0)
    return false;
  for (const auto &entry : fs::directory_iterator(directory))
    if (entry.path().filename() != ".publish.lock")
      return false;
  return true;
}
#endif

} // namespace

int main(int argc, char **argv) {
  SmallString<128> scratch;
  if (auto error = sys::fs::createUniqueDirectory("loom-cache-test", scratch)) {
    errs() << error.message() << '\n';
    return 1;
  }
  auto cleanup = scope_exit([&] { sys::fs::remove_directories(scratch); });
  const fs::path board(scratch.str().str());
  if (argc == 2 && StringRef(argv[1]) == "--disabled")
    return !CompileCache::open(scratch) && fs::is_empty(board) ? 0 : 1;
  if (!cacheEntries(board) || !warmSession(board / "warm")) {
    errs() << "compile cache key, integrity, validation or eviction check "
              "failed\n";
    return 1;
  }
#ifndef _WIN32
  if (!heldLock(board / "locked")) {
    errs()
        << "compile cache did not skip the batch after one bounded lock wait\n";
    return 1;
  }
#endif
  return 0;
}
