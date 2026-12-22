/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Compiler/AbiFingerprintCore.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <vector>

namespace hip::compiler {

namespace {

bool isBindable(const llvm::GlobalValue &value) {
  // linkonce/weak_odr definitions are compiler- or header-emitted copies
  // (__clang_call_terminate, UCRT inline printf) that differ per target.
  if (value.isDeclaration() ||
      !(value.hasExternalLinkage() || value.hasWeakAnyLinkage()))
    return false;
  llvm::StringRef name = value.getName();
  // Itanium (_Z), MSVC (?, or \01? once escaped) and LLVM-reserved names.
  return !name.empty() && !name.starts_with("_Z") && !name.starts_with("?") &&
         !name.starts_with("\1") && !name.starts_with("llvm.");
}

std::string line(llvm::StringRef kind, llvm::StringRef name,
                 const llvm::Type *type) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << kind << ' ' << name << " : ";
  type->print(os);
  return text;
}

} // namespace

std::string abiDigest(llvm::StringRef text) {
  const auto hash = llvm::SHA256::hash(llvm::arrayRefFromStringRef(text));
  return llvm::toHex(llvm::ArrayRef<uint8_t>(hash).take_front(8),
                     /*LowerCase=*/true);
}

std::string canonicalModuleInterface(const llvm::Module &module) {
  std::vector<std::string> lines;
  for (const llvm::Function &fn : module.functions())
    if (isBindable(fn))
      lines.push_back(line("fn", fn.getName(), fn.getFunctionType()));
  for (const llvm::GlobalVariable &var : module.globals())
    if (isBindable(var))
      lines.push_back(line("var", var.getName(), var.getValueType()));
  for (const llvm::GlobalAlias &alias : module.aliases())
    if (isBindable(alias))
      lines.push_back(line("alias", alias.getName(), alias.getValueType()));
  std::sort(lines.begin(), lines.end());

  std::string text;
  for (const std::string &l : lines) {
    text += l;
    text += '\n';
  }
  return text;
}

std::string hashModuleInterface(const llvm::Module &module) {
  return abiDigest(canonicalModuleInterface(module));
}

std::optional<std::string> hashBitcodeInterface(llvm::MemoryBufferRef buffer,
                                                std::string &error) {
  llvm::LLVMContext context;
  auto module = llvm::getLazyBitcodeModule(buffer, context);
  if (!module) {
    error = llvm::toString(module.takeError());
    return std::nullopt;
  }
  return hashModuleInterface(**module);
}

std::string normalizeSchemaText(llvm::StringRef text) {
  std::string out;
  bool pendingSpace = false;
  auto isWord = [](char c) { return llvm::isAlnum(c) || c == '_'; };
  // Whitespace only separates two word tokens; next to punctuation it is
  // formatting, so `a:[int]` and `a: [ int ]` normalize the same.
  auto emit = [&](char c) {
    if (pendingSpace && !out.empty() && isWord(out.back()) && isWord(c))
      out += ' ';
    pendingSpace = false;
    out += c;
  };

  for (size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '/' && i + 1 < text.size() && text[i + 1] == '/') {
      i = text.find('\n', i);
      if (i == llvm::StringRef::npos)
        break;
      pendingSpace = true;
      continue;
    }
    if (c == '/' && i + 1 < text.size() && text[i + 1] == '*') {
      i = text.find("*/", i + 2);
      if (i == llvm::StringRef::npos)
        break;
      ++i;
      pendingSpace = true;
      continue;
    }
    if (llvm::isSpace(c)) {
      pendingSpace = true;
      continue;
    }
    if (c == '"') {
      emit(c);
      for (++i; i < text.size(); ++i) {
        out += text[i];
        if (text[i] == '\\' && i + 1 < text.size())
          out += text[++i];
        else if (text[i] == '"')
          break;
      }
      continue;
    }
    emit(c);
  }
  return out;
}

std::string hashSchemaText(llvm::StringRef text) {
  return abiDigest(normalizeSchemaText(text));
}

std::string runtimeAbiDigest(llvm::StringRef interfaceDigest,
                             llvm::StringRef schemaDigest) {
  return abiDigest(
      ("interface=" + interfaceDigest + ";schema=" + schemaDigest).str());
}

} // namespace hip::compiler
