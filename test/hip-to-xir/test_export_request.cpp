#include "hip/Compiler/XirExportRequest.h"

#include <functional>
#include <iostream>
#include <vector>

using hip::compiler::runXirExport;
using hip::compiler::XirExportRequest;

static void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <typename Action>
static void expectFailure(Action action) {
  bool failed = false;
  try {
    action();
  } catch (const std::exception &) {
    failed = true;
  }
  require(failed, "Expected failure");
}

int main() {
  const auto root =
      std::filesystem::temp_directory_path() /
      ("hip-xir-request-test-" + std::to_string(std::random_device{}()));
  if (!std::filesystem::create_directory(root))
    return 1;
  const std::vector<std::pair<std::string, std::function<void()>>> tests = {
      {"success",
       [&] {
         const auto output = root / "success.mlir";
         std::filesystem::path directory;
         {
           XirExportRequest request(output);
           auto options = request.providerOptions();
           directory = options.at("xir_export_dir");
           require(std::filesystem::exists(options.at("config_file")),
                   "Missing export configuration");
           require(options.at("XLNX_model_clone_external_data_threshold") ==
                       std::to_string(std::numeric_limits<int64_t>::max()),
                   "Export must request inline constants");
           runXirExport(directory, [](const std::string &path) {
             std::ofstream(path) << "module {}\n";
           });
           request.publish();
           require(std::filesystem::file_size(output) > 0, "Missing output");
         }
         require(!std::filesystem::exists(directory),
                 "Leaked staging directory");
       }},
      {"missing callback",
       [&] {
         XirExportRequest request(root / "missing.mlir");
         expectFailure([&] { request.publish(); });
       }},
      {"empty output",
       [&] {
         XirExportRequest request(root / "empty.mlir");
         runXirExport(
             request.providerOptions().at("xir_export_dir"),
             [](const std::string &path) { std::ofstream file(path); });
         expectFailure([&] { request.publish(); });
       }},
      {"failed conversion",
       [&] {
         XirExportRequest request(root / "failed.mlir");
         expectFailure([&] {
           runXirExport(request.providerOptions().at("xir_export_dir"),
                        [](const std::string &path) {
                          std::ofstream(path) << "partial output\n";
                          throw std::runtime_error("unsupported operation");
                        });
         });
         expectFailure([&] { request.publish(); });
         require(!std::filesystem::exists(root / "failed.mlir"),
                 "Published a failed conversion");
       }},
      {"multiple graphs",
       [&] {
         XirExportRequest request(root / "multiple.mlir");
         auto directory = request.providerOptions().at("xir_export_dir");
         runXirExport(directory, [](const std::string &path) {
           std::ofstream(path) << "first graph\n";
         });
         expectFailure([&] {
           runXirExport(directory, [](const std::string &path) {
             std::ofstream(path) << "second graph\n";
           });
         });
         expectFailure([&] { request.publish(); });
       }},
      {"failure stays sticky",
       [&] {
         XirExportRequest request(root / "sticky.mlir");
         auto directory = request.providerOptions().at("xir_export_dir");
         expectFailure([&] {
           runXirExport(directory, [](const std::string &) {
             throw std::runtime_error("failed");
           });
         });
         expectFailure([&] {
           runXirExport(directory, [](const std::string &path) {
             std::ofstream(path) << "later graph\n";
           });
         });
         expectFailure([&] { request.publish(); });
       }},
      {"existing destination",
       [&] {
         const auto output = root / "existing.mlir";
         std::ofstream(output) << "existing\n";
         expectFailure([&] { XirExportRequest request(output); });
         std::string line;
         std::ifstream input(output);
         std::getline(input, line);
         require(line == "existing", "Overwrote existing output");
       }},
      {"destination appeared during export",
       [&] {
         const auto output = root / "appeared.mlir";
         XirExportRequest request(output);
         runXirExport(request.providerOptions().at("xir_export_dir"),
                      [](const std::string &path) {
                        std::ofstream(path) << "new output\n";
                      });
         std::ofstream(output) << "existing\n";
         expectFailure([&] { request.publish(); });
       }},
      {"missing parent directory",
       [&] {
         expectFailure([&] {
           XirExportRequest request(root / "missing-parent" / "model.mlir");
         });
       }},
      {"cleanup without publication",
       [&] {
         std::filesystem::path directory;
         {
           XirExportRequest request(root / "abandoned.mlir");
           directory = request.providerOptions().at("xir_export_dir");
         }
         require(!std::filesystem::exists(directory),
                 "Leaked staging directory");
       }},
  };
  unsigned failures = 0;
  for (const auto &test : tests) {
    try {
      test.second();
      std::cout << "PASS: " << test.first << '\n';
    } catch (const std::exception &error) {
      ++failures;
      std::cerr << "FAIL: " << test.first << ": " << error.what() << '\n';
    }
  }
  std::filesystem::remove_all(root);
  return failures ? 1 : 0;
}
