/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "ToolRunner.h"
#include "Utf8Path.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Errno.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Program.h"

#ifndef _WIN32
#include <signal.h>
#include <sys/wait.h>
#endif

#include <chrono>
#include <mutex>
#include <optional>
#include <thread>

using namespace llvm;
namespace fs = std::filesystem;

namespace mlir::hip::loom {
namespace {
#ifndef _WIN32
// LLVM's timed POSIX wait uses a process-wide alarm and can reap another
// worker's child on timeout. Wait for this PID against a monotonic deadline.
int waitForTool(sys::ProcessInfo process, unsigned timeoutSeconds,
                std::string &error) {
  using namespace std::chrono;
  auto deadline = steady_clock::now() + seconds(timeoutSeconds);
  int status;
  for (;;) {
    pid_t waited =
        sys::RetryAfterSignal(-1, ::waitpid, process.Pid, &status, WNOHANG);
    if (waited == process.Pid)
      break;
    if (waited == -1) {
      error = "Error waiting for child process: " + sys::StrError(errno);
      return -1;
    }
    if (steady_clock::now() >= deadline) {
      ::kill(process.Pid, SIGKILL);
      pid_t reaped =
          sys::RetryAfterSignal(-1, ::waitpid, process.Pid, &status, 0);
      error = reaped == process.Pid
                  ? "Child timed out: "
                  : "Child timed out but wouldn't die: " + sys::StrError(errno);
      return -2;
    }
    std::this_thread::sleep_for(milliseconds(2));
  }
  if (WIFEXITED(status)) {
    int result = WEXITSTATUS(status);
    if (result == 126 || result == 127) {
      error = result == 126 ? "Program could not be executed"
                            : sys::StrError(ENOENT);
      return -1;
    }
    return result;
  }
  if (WIFSIGNALED(status)) {
    error = "Terminated by signal " + std::to_string(WTERMSIG(status));
    return -2;
  }
  error = "Unexpected child process status";
  return -1;
}
#endif

} // namespace

Error runCompilerTool(const fs::path &package, const fs::path &log,
                      StringRef name, std::vector<std::string> args,
                      unsigned timeoutSeconds,
                      ArrayRef<std::string> environment) {
#ifdef _WIN32
  fs::path executable = package / "bin" / (name.str() + ".exe");
#else
  fs::path executable = package / "bin" / name.str();
#endif
  args.insert(args.begin(), utf8(executable));
  SmallVector<StringRef> argv(args.begin(), args.end());
  SmallVector<StringRef> env(environment.begin(), environment.end());
  std::optional<ArrayRef<StringRef>> childEnvironment;
  if (!environment.empty())
    childEnvironment = env;
  std::string logName = utf8(log), error;
  std::optional<StringRef> redirects[] = {StringRef(), StringRef(), logName};
  // A Windows child inherits every inheritable handle open when it is
  // created, including another compile's redirected log, which then stays
  // open after that compile's tool exits and blocks its next tool from
  // reopening the log. Create one tool at a time, so no other thread holds an
  // open redirect while a child is created; the tools still run in parallel.
  // POSIX shares the creation path. Its lock cost is small next to tool runs.
  static std::mutex creation;
  sys::ProcessInfo process;
  {
    std::lock_guard<std::mutex> lock(creation);
    process = sys::ExecuteNoWait(argv.front(), argv, childEnvironment,
                                 redirects, 0, &error);
  }
  int status = -1;
  if (process.Pid != sys::ProcessInfo::InvalidPid) {
#ifdef _WIN32
    status = sys::Wait(process, timeoutSeconds, &error).ReturnCode;
#else
    status = waitForTool(process, timeoutSeconds, error);
#endif
  }
  if (status == 0)
    return Error::success();
  auto diagnostics = MemoryBuffer::getFile(logName);
  return createStringError(
      "%s exited with status %d: %s%s", name.str().c_str(), status,
      error.c_str(),
      diagnostics ? (*diagnostics)->getBuffer().take_front(8192).str().c_str()
                  : "");
}

} // namespace mlir::hip::loom
