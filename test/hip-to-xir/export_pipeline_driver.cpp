#include "hip/Compiler/CompilerDriver.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

int main(int argc, char **argv) {
  if (argc != 3 && argc != 4)
    return 2;
  auto input = llvm::MemoryBuffer::getFile(argv[1]);
  if (!input)
    return 2;
  hip::compiler::CompilerDriver driver;
  std::string error;
  std::vector<hip::compiler::XirExportInitializer> initializers;
  if (argc == 4) {
    auto manifest = llvm::MemoryBuffer::getFile(argv[3]);
    if (!manifest)
      return 2;
    auto parsed = llvm::json::parse((*manifest)->getBuffer());
    if (!parsed) {
      llvm::consumeError(parsed.takeError());
      return 2;
    }
    auto *records = parsed->getAsArray();
    if (!records)
      return 2;
    for (auto &record : *records) {
      auto *object = record.getAsObject();
      if (!object)
        return 2;
      auto name = object->getString("name");
      auto storage = object->getString("storage");
      auto *shape = object->getArray("shape");
      auto *data = object->getArray("data");
      if (!name || !storage || !shape || !data ||
          (*storage != "int4" && *storage != "uint4"))
        return 2;
      hip::compiler::XirExportInitializer initializer;
      initializer.name = name->str();
      initializer.storage = *storage == "int4"
                                ? hip::compiler::XirPackedStorage::Int4
                                : hip::compiler::XirPackedStorage::UInt4;
      for (auto &dimension : *shape) {
        auto value = dimension.getAsInteger();
        if (!value)
          return 2;
        initializer.shape.push_back(*value);
      }
      for (auto &byte : *data) {
        auto value = byte.getAsInteger();
        if (!value || *value < 0 || *value > 255)
          return 2;
        initializer.data.push_back(static_cast<uint8_t>(*value));
      }
      initializers.push_back(std::move(initializer));
    }
  }
  if (!driver.exportXir((*input)->getBuffer(), argv[2], error, initializers)) {
    llvm::errs() << error << '\n';
    return 1;
  }
  return 0;
}
