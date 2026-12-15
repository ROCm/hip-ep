#ifndef HIP_COMPILER_XIR_EXPORT_INITIALIZERS_H
#define HIP_COMPILER_XIR_EXPORT_INITIALIZERS_H

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace hip::compiler {

enum class XirPackedStorage { Int4, UInt4 };

struct XirExportInitializer {
  std::string name;
  std::vector<int64_t> shape;
  XirPackedStorage storage;
  std::vector<uint8_t> data;
};

namespace detail {
inline thread_local const std::vector<XirExportInitializer> *xirInitializers =
    nullptr;
}

class ScopedXirExportInitializers {
public:
  explicit ScopedXirExportInitializers(
      std::vector<XirExportInitializer> initializers)
      : initializers_(std::move(initializers)), previous_(detail::xirInitializers) {
    detail::xirInitializers = &initializers_;
  }
  ~ScopedXirExportInitializers() { detail::xirInitializers = previous_; }
  ScopedXirExportInitializers(const ScopedXirExportInitializers &) = delete;
  ScopedXirExportInitializers &
  operator=(const ScopedXirExportInitializers &) = delete;

private:
  std::vector<XirExportInitializer> initializers_;
  const std::vector<XirExportInitializer> *previous_;
};

inline const std::vector<XirExportInitializer> &currentXirExportInitializers() {
  static const std::vector<XirExportInitializer> empty;
  return detail::xirInitializers ? *detail::xirInitializers : empty;
}

}

#endif
