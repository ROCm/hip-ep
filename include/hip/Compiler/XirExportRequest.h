#ifndef HIP_COMPILER_XIR_EXPORT_REQUEST_H
#define HIP_COMPILER_XIR_EXPORT_REQUEST_H

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace hip::compiler {

class XirExportRequest {
public:
  explicit XirExportRequest(const std::filesystem::path &destination)
      : destination_(std::filesystem::absolute(destination)) {
    if (std::filesystem::exists(destination_))
      throw std::runtime_error("XIR destination already exists: " +
                               destination_.string());
    if (!std::filesystem::is_directory(destination_.parent_path()))
      throw std::runtime_error("XIR destination directory does not exist");
    std::random_device random;
    for (unsigned attempt = 0; attempt < 32; ++attempt) {
      auto candidate = destination_.parent_path() /
                       (".hip-xir-export-" + std::to_string(random()));
      if (std::filesystem::create_directory(candidate)) {
        directory_ = std::move(candidate);
        break;
      }
    }
    if (directory_.empty())
      throw std::runtime_error("Cannot create a unique XIR export directory");
    try {
      std::ofstream config;
      config.exceptions(std::ios::failbit | std::ios::badbit);
      config.open(directory_ / "config.json");
      config << R"({"passes":[{"name":"init","plugin":"morphizen-pass-init"},
{"name":"mlir-pass","plugin":"morphizen-level1-pass-xir-export"}],
"target":"xir-export","targets":[{"name":"xir-export",
"pass":["init","mlir-pass"]}]})";
      config.close();
    } catch (...) {
      cleanup();
      throw;
    }
  }

  XirExportRequest(const XirExportRequest &) = delete;
  XirExportRequest &operator=(const XirExportRequest &) = delete;
  ~XirExportRequest() {
    cleanup();
  }

  std::unordered_map<std::string, std::string> providerOptions() const {
    return {{"config_file", (directory_ / "config.json").string()},
            {"target", "xir-export"},
            {"xir_export_dir", directory_.string()},
            {"XLNX_model_clone_external_data_threshold",
             std::to_string(std::numeric_limits<int64_t>::max())}};
  }

  void publish() {
    if (std::filesystem::exists(directory_ / "failed"))
      throw std::runtime_error("XIR export failed; see the EP diagnostics");
    auto output = directory_ / "model.xir.mlir";
    if (!std::filesystem::is_regular_file(output) ||
        std::filesystem::file_size(output) == 0)
      throw std::runtime_error("HIP-EP did not export XIR; check that the EP "
                               "was built with HIPDNN_EP_ENABLE_XIR=ON");
    if (std::filesystem::exists(destination_))
      throw std::runtime_error("XIR destination already exists: " +
                               destination_.string());
    std::filesystem::rename(output, destination_);
  }

private:
  void cleanup() noexcept {
    std::error_code ignored;
    if (!directory_.empty())
      std::filesystem::remove_all(directory_, ignored);
  }

  std::filesystem::path destination_;
  std::filesystem::path directory_;
};

template <typename Exporter>
void runXirExport(const std::filesystem::path &directory, Exporter exporter) {
  try {
    if (!std::filesystem::create_directory(directory / "claimed"))
      throw std::runtime_error("XIR export requires exactly one whole-model "
                               "compilation, not multiple EP subgraphs");
    exporter((directory / "model.xir.mlir").string());
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(directory / "model.xir.mlir", ignored);
    std::ofstream failure(directory / "failed");
    failure << "XIR export failed\n";
    throw;
  }
}

} // namespace hip::compiler

#endif
