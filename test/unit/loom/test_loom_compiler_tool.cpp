/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "ToolRunner.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Errno.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <cerrno>
#include <filesystem>
#include <future>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;
using mlir::hip::loom::runCompilerTool;

int main() {
  llvm::SmallString<128> scratch;
  if (auto error =
          llvm::sys::fs::createUniqueDirectory("loom-tool-test", scratch)) {
    llvm::errs() << error.message() << '\n';
    return 1;
  }
  auto cleanup =
      llvm::scope_exit([&] { llvm::sys::fs::remove_directories(scratch); });
  fs::path package(scratch.str().str());
  std::error_code error;
  fs::create_directory(package / "bin", error);
  if (!error)
    fs::create_symlink("/bin/sh", package / "bin/tool", error);
  if (error) {
    llvm::errs() << error.message() << '\n';
    return 1;
  }

  auto start = [&](const char *log, const char *script, unsigned timeout) {
    return std::async(std::launch::async, [&, log, script, timeout] {
      return llvm::toString(runCompilerTool(package, package / log, "tool",
                                            {"-c", script}, timeout));
    });
  };
  auto readLog = [&](const char *log) {
    auto buffer = llvm::MemoryBuffer::getFile((package / log).string());
    return buffer ? (*buffer)->getBuffer().str() : std::string();
  };

  // The host must retain its own timer while a tool times out and the other
  // tools continue. Each script writes a distinct marker to its own log.
  ::alarm(60);
  auto first = start("first", "sleep 2; echo first >&2", 10);
  auto slow = start("slow", "echo slow >&2; exec sleep 30", 1);
  auto last = start("last", "sleep 2; echo last >&2", 10);
  auto timedOut = slow.get();
  auto firstError = first.get();
  auto lastError = last.get();
  auto hostTimer = ::alarm(0);
  int status;
  pid_t child =
      llvm::sys::RetryAfterSignal(-1, ::waitpid, -1, &status, WNOHANG);
  bool reaped = child == -1 && errno == ECHILD;
  if (timedOut != "tool exited with status -2: Child timed out: slow\n" ||
      !firstError.empty() || !lastError.empty() ||
      readLog("first") != "first\n" || readLog("last") != "last\n" ||
      !hostTimer || !reaped) {
    llvm::errs() << "Unexpected tool timeout results\n"
                 << "timed-out tool: " << timedOut << '\n'
                 << "first tool: " << firstError << '\n'
                 << "last tool: " << lastError << '\n'
                 << "host timer: " << hostTimer << '\n'
                 << "all children reaped: " << reaped << '\n';
    return 1;
  }
  return 0;
}
