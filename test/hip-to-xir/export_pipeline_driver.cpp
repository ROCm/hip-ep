#include "hip/Compiler/CompilerDriver.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto input = llvm::MemoryBuffer::getFile(argv[1]);
  if (!input)
    return 2;
  hip::compiler::CompilerDriver driver;
  std::string error;
  if (!driver.exportXir((*input)->getBuffer(), argv[2], error)) {
    llvm::errs() << error << '\n';
    return 1;
  }
  return 0;
}
