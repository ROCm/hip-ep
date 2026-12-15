#include "hip/Compiler/XirExportInitializers.h"

#include <future>
#include <iostream>
#include <stdexcept>

using hip::compiler::currentXirExportInitializers;
using hip::compiler::ScopedXirExportInitializers;
using hip::compiler::XirExportInitializer;
using hip::compiler::XirPackedStorage;

static void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

int main() {
  try {
    require(currentXirExportInitializers().empty(), "Unexpected initial scope");
    {
      std::vector<XirExportInitializer> input{
          {"outer", {3}, XirPackedStorage::Int4, {248, 160}}};
      ScopedXirExportInitializers outer(input);
      input.front().data.front() = 0;
      input.clear();
      require(currentXirExportInitializers().front().data.front() == 248,
              "Snapshot does not own its bytes");
      {
        ScopedXirExportInitializers empty({});
        require(currentXirExportInitializers().empty(), "Empty scope leaked");
      }
      require(currentXirExportInitializers().front().name == "outer",
              "Outer scope was not restored");
      try {
        ScopedXirExportInitializers inner(
            {{"inner", {}, XirPackedStorage::UInt4, {15}}});
        require(currentXirExportInitializers().front().name == "inner",
                "Inner scope was not installed");
        throw 1;
      } catch (int) {
      }
      require(currentXirExportInitializers().front().name == "outer",
              "Exception did not restore outer scope");
      std::promise<void> installed;
      std::promise<void> release;
      auto ready = installed.get_future();
      auto resume = release.get_future();
      auto worker = std::async(std::launch::async, [&] {
        bool initiallyEmpty = currentXirExportInitializers().empty();
        bool isolated = false;
        {
          ScopedXirExportInitializers scope(
              {{"worker", {}, XirPackedStorage::Int4, {8}}});
          installed.set_value();
          resume.wait();
          isolated = currentXirExportInitializers().front().name == "worker";
        }
        return initiallyEmpty && isolated && currentXirExportInitializers().empty();
      });
      ready.wait();
      bool mainIsolated = currentXirExportInitializers().front().name == "outer";
      release.set_value();
      require(worker.get() && mainIsolated, "Thread scopes were not isolated");
    }
    require(currentXirExportInitializers().empty(), "Snapshot scope leaked");
    std::cout << "PASS: ownership, nesting, exception cleanup, thread isolation\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
