/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// option-gen: reads the option tables (YAML), checks them and writes C++.
//
//   option-gen <TablesData.inc> <Keys.h> <hardware.yaml> <entry.yaml>...
//
// This file reads the shape of the files (which keys, lists, values) and
// writes the result; buildTables() (lib/Options/tables) checks what the
// entries mean.
// Every error points at its file, line and column.

#include "RawTables.h"
#include "TableBuilder.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/YAMLParser.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <map>
#include <string>
#include <vector>

using namespace llvm;
using namespace hip::options;
using namespace hip::options::detail;

namespace {

//===----------------------------------------------------------------------===//
// YAML -> RawTables
//===----------------------------------------------------------------------===//

/// A YAML document as a tree. LLVM's parser streams (a value is gone once the
/// next key is read), so each document is copied into this first.
struct Y {
  enum class Kind { Null, Scalar, Map, Seq } kind = Kind::Null;
  std::string text;                           ///< Scalar
  std::vector<std::pair<std::string, Y>> map; ///< Map, in file order
  std::vector<Y> seq;                         ///< Seq
  SMLoc loc;
};

using Map = std::vector<std::pair<std::string, const Y *>>;

class Reader {
public:
  SourceMgr sm;
  std::vector<SMLoc> sources; ///< SourceRef -> location
  RawTables raw;

  [[noreturn]] void fail(SMLoc loc, const Twine &message) {
    sm.PrintMessage(loc, SourceMgr::DK_Error, message);
    std::exit(1);
  }
  [[noreturn]] void fail(const Y *n, const Twine &message) {
    fail(n->loc, message);
  }

  Y tree(yaml::Node *n) {
    Y y;
    y.loc = n->getSourceRange().Start;
    SmallString<64> storage;
    if (auto *s = dyn_cast<yaml::ScalarNode>(n)) {
      y.kind = Y::Kind::Scalar;
      y.text = s->getValue(storage).str();
    } else if (auto *b = dyn_cast<yaml::BlockScalarNode>(n)) {
      y.kind = Y::Kind::Scalar;
      y.text = b->getValue().str();
    } else if (auto *m = dyn_cast<yaml::MappingNode>(n)) {
      y.kind = Y::Kind::Map;
      for (yaml::KeyValueNode &kv : *m) {
        auto *key = dyn_cast_or_null<yaml::ScalarNode>(kv.getKey());
        if (!key)
          fail(kv.getKey()->getSourceRange().Start, "expected a plain key");
        y.map.push_back({key->getValue(storage).str(), tree(kv.getValue())});
      }
    } else if (auto *q = dyn_cast<yaml::SequenceNode>(n)) {
      y.kind = Y::Kind::Seq;
      for (yaml::Node &item : *q)
        y.seq.push_back(tree(&item));
    } else if (!isa<yaml::NullNode>(n)) {
      fail(y.loc, "anchors, aliases and tags are not used in these tables");
    }
    return y;
  }

  /// Calls `each` for every document of every file.
  template <typename F> void read(StringRef path, F each) {
    ErrorOr<std::unique_ptr<MemoryBuffer>> buf = MemoryBuffer::getFile(path);
    if (!buf) {
      errs() << path << ": " << buf.getError().message() << "\n";
      std::exit(1);
    }
    unsigned id = sm.AddNewSourceBuffer(std::move(*buf), SMLoc());
    yaml::Stream stream(sm.getMemoryBuffer(id)->getMemBufferRef(), sm);
    for (yaml::Document &doc : stream) {
      Y root;
      if (yaml::Node *n = doc.getRoot())
        root = tree(n);
      if (stream.failed())
        std::exit(1); // the parser has printed the error
      if (root.kind != Y::Kind::Null)
        each(&root);
    }
  }

  void entry(const Y *root) {
    Map m = mapping(root);
    RawEntry e;
    e.where = ref(root);
    e.kind = text(m, "kind", root);
    static const std::map<std::string, std::vector<StringRef>> keys = {
        {"option", {"implies", "requires", "params"}},
        {"setting",
         {"type", "default_value", "allowed_values", "range", "power_of_two"}},
        {"capability", {"type", "narrowing", "consumer"}}};
    auto kind = keys.find(e.kind);
    if (kind == keys.end())
      fail(find(m, "kind"),
           "unknown kind '" + e.kind + "' (option, setting, capability)");
    std::vector<StringRef> allowed = {"name", "kind", "description", "owner",
                                      "available_from"};
    allowed.insert(allowed.end(), kind->second.begin(), kind->second.end());
    only(m, allowed, e.kind);
    e.name = text(m, "name", root);
    e.description = text(m, "description", root);
    if (e.kind == "capability") {
      e.type = text(m, "type", root);
      e.narrowing = text(m, "narrowing", root);
      e.consumer = text(m, "consumer", root);
    } else if (e.kind == "setting") {
      e.type = text(m, "type", root);
      e.defaultText = text(m, "default_value", root);
      e.domain = domain(m);
    } else {
      e.implies = list(find(m, "implies"));
      e.requires_ = list(find(m, "requires"));
      if (const Y *params = find(m, "params"))
        for (const Y *p : sequence(params))
          e.params.push_back(param(p));
    }
    raw.entries.push_back(std::move(e));
  }

  void hardware(const Y *root) {
    Map top = mapping(root);
    only(top, {"families", "chips", "generic targets", "default"},
         "the hardware file");

    struct Column {
      const Y *node = nullptr;
      std::vector<RawCell> is;
      std::map<size_t, std::vector<RawCell>> levels; ///< level -> cells
    };
    auto column = [&](const Y *n, std::vector<StringRef> extra,
                      const Twine &what) {
      Map m = mapping(n);
      Column c{n, {}, {}};
      for (auto &[key, value] : m) {
        StringRef k(key);
        unsigned level = 0;
        if (k.consume_front("level ")) {
          if (k.getAsInteger(10, level))
            fail(value, "'" + key + "' is not 'level <number>'");
          c.levels[level] = cells(value);
        } else if (key == "is") {
          c.is = cells(value);
        } else if (!is_contained(extra, key)) {
          fail(value, "unknown key '" + key + "' in " + what +
                          " (allowed: is, level <k>, " + join(extra, ", ") +
                          ")");
        }
      }
      return c;
    };

    struct Family {
      Column col;
      std::vector<std::pair<std::string, const Y *>> chips;
      std::vector<std::vector<RawCell>> levels;
    };
    std::vector<std::pair<std::string, Family>> families;
    std::map<std::string, size_t> familyOf; // chip -> index in families
    for (auto &[name, node] : mapping(find(top, "families"))) {
      Family f{
          column(node, {"description", "chips"}, "family " + name), {}, {}};
      Map m = mapping(node);
      for (const Y *chip : sequence(find(m, "chips"))) {
        std::string c = scalar(chip);
        if (!familyOf.emplace(c, families.size()).second)
          fail(chip, "chip " + c + " is in two families");
        f.chips.push_back({c, chip});
      }
      for (size_t k = 0; k < f.col.levels.size(); ++k) {
        if (!f.col.levels.count(k))
          fail(node, "family " + name + ": level " + Twine(k) + " is missing");
        f.levels.push_back(f.col.levels[k]);
      }
      families.push_back({name, std::move(f)});
    }

    // A column's levels: the family's, each `level k` of its own replacing one.
    auto levels = [&](const Family &f, const Column &own, const Twine &what) {
      std::vector<std::vector<RawCell>> out = f.levels;
      for (auto &[k, cs] : own.levels) {
        if (k >= out.size())
          fail(own.node,
               what + ": level " + Twine(k) + " is beyond its family's levels");
        out[k] = cs;
      }
      return out;
    };

    std::map<std::string, Column> chipOwn;
    if (const Y *chips = find(top, "chips"))
      for (auto &[name, node] : mapping(chips)) {
        if (!familyOf.count(name))
          fail(node, "chip " + name + " is in no family");
        chipOwn[name] = column(node, {"description"}, "chip " + name);
      }
    for (auto &[family, f] : families)
      for (auto &[chip, node] : f.chips) {
        const Column &own = chipOwn[chip];
        raw.hardware.push_back({chip,
                                false,
                                {},
                                f.col.is,
                                own.is,
                                levels(f, own, "chip " + chip),
                                ref(node)});
      }

    if (const Y *generic = find(top, "generic targets"))
      for (auto &[name, node] : mapping(generic)) {
        Column own = column(node, {"description", "family", "members"},
                            "generic target " + name);
        Map m = mapping(node);
        std::string familyName = text(m, "family", node);
        auto f = llvm::find_if(families,
                               [&](auto &x) { return x.first == familyName; });
        if (f == families.end())
          fail(find(m, "family"), "unknown family '" + familyName + "'");
        RawHardware h{
            name,     true,
            {},       f->second.col.is,
            own.is,   levels(f->second, own, "generic target " + name),
            ref(node)};
        std::vector<std::string> members = {familyName};
        if (const Y *n = find(m, "members"))
          members = list(n);
        for (const std::string &member : members) {
          auto mf = llvm::find_if(families,
                                  [&](auto &x) { return x.first == member; });
          if (mf == families.end())
            h.members.push_back(member); // a chip; the builder checks it exists
          else
            for (auto &chip : mf->second.chips)
              h.members.push_back(chip.first);
        }
        raw.hardware.push_back(std::move(h));
      }

    // The default target has no ISA and no family: its own `is` and
    // `level k` entries are all of it.
    if (const Y *node = find(top, "default")) {
      Column own = column(node, {"description"}, "the default hardware target");
      RawHardware h;
      h.name = defaultHardwareName;
      h.isDefault = true;
      h.own = own.is;
      for (size_t k = 0; k < own.levels.size(); ++k) {
        if (!own.levels.count(k))
          fail(node, "default: level " + Twine(k) + " is missing");
        h.levels.push_back(own.levels[k]);
      }
      h.where = ref(node);
      raw.hardware.push_back(std::move(h));
    }
  }

private:
  SourceRef ref(const Y *n) {
    sources.push_back(n->loc);
    return sources.size() - 1;
  }

  std::string scalar(const Y *n) {
    if (n->kind != Y::Kind::Scalar)
      fail(n, "expected a single value");
    return n->text;
  }

  std::vector<const Y *> sequence(const Y *n) {
    if (n->kind != Y::Kind::Seq)
      fail(n, "expected a list");
    std::vector<const Y *> out;
    for (const Y &item : n->seq)
      out.push_back(&item);
    return out;
  }

  std::vector<std::string> list(const Y *n) {
    std::vector<std::string> out;
    if (n)
      for (const Y *item : sequence(n))
        out.push_back(scalar(item));
    return out;
  }

  /// `+a b.c=1 ...`: one cell per whitespace-separated token.
  std::vector<RawCell> cells(const Y *n) {
    std::vector<RawCell> out;
    std::string line = scalar(n);
    SmallVector<StringRef> tokens;
    SplitString(line, tokens); // on any whitespace
    for (StringRef token : tokens)
      out.push_back({token.str(), ref(n)});
    return out;
  }

  Map mapping(const Y *n) {
    if (n->kind != Y::Kind::Map)
      fail(n, "expected 'key: value' entries");
    Map out;
    for (const auto &[key, value] : n->map) {
      if (find(out, key))
        fail(&value, "'" + key + "' appears twice");
      out.push_back({key, &value});
    }
    return out;
  }

  static const Y *find(const Map &m, StringRef key) {
    for (auto &[k, v] : m)
      if (k == key)
        return v;
    return nullptr;
  }

  void only(const Map &m, ArrayRef<StringRef> allowed, const Twine &what) {
    for (auto &[key, value] : m)
      if (!is_contained(allowed, key))
        fail(value, "unknown key '" + key + "' in " + what +
                        " (allowed: " + join(allowed, ", ") + ")");
  }

  std::string text(const Map &m, StringRef key, const Y *owner) {
    const Y *n = find(m, key);
    if (!n)
      fail(owner, "'" + key + "' is required");
    return scalar(n);
  }

  RawDomain domain(const Map &m) {
    RawDomain d;
    int given = 0;
    if (const Y *n = find(m, "allowed_values")) {
      d.kind = RawDomain::Kind::OneOf;
      d.values = list(n);
      ++given;
    }
    if (const Y *n = find(m, "range")) {
      std::vector<std::string> bounds = list(n);
      if (bounds.size() != 2 || StringRef(bounds[0]).getAsInteger(10, d.lo) ||
          StringRef(bounds[1]).getAsInteger(10, d.hi))
        fail(n, "range is [<min>, <max>]");
      d.kind = RawDomain::Kind::Range;
      ++given;
    }
    if (const Y *n = find(m, "power_of_two")) {
      if (scalar(n) != "true")
        fail(n, "power_of_two is 'true' or absent");
      d.kind = RawDomain::Kind::PowerOfTwo;
      ++given;
    }
    if (given > 1)
      fail(m.front().second,
           "at most one of allowed_values, range, power_of_two");
    return d;
  }

  RawParam param(const Y *n) {
    Map m = mapping(n);
    only(m,
         {"name", "type", "default_value", "allowed_values", "range",
          "power_of_two", "description"},
         "a param");
    return {text(m, "name", n),
            text(m, "type", n),
            text(m, "default_value", n),
            text(m, "description", n),
            domain(m),
            ref(n)};
  }
};

//===----------------------------------------------------------------------===//
// Emission
//===----------------------------------------------------------------------===//

std::string cppStr(StringRef s) {
  std::string out;
  raw_string_ostream os(out);
  os << '"';
  os.write_escaped(s);
  os << '"';
  return out;
}

/// INT64_MIN has no literal of its own.
std::string cppInt(int64_t i) {
  return i == INT64_MIN ? "(-9223372036854775807 - 1)" : std::to_string(i);
}

/// One line, no trailing backslash (which would splice the next line).
std::string comment(StringRef s) {
  std::string out;
  for (char c : s)
    out += (c == '\n' || c == '\r') ? ' ' : c;
  while (!out.empty() && (out.back() == '\\' || out.back() == ' '))
    out.pop_back();
  return out;
}

std::string strs(const StringList &items) {
  std::vector<std::string> q;
  for (const std::string &s : items)
    q.push_back(cppStr(s));
  return "{" + join(q, ", ") + "}";
}

std::string cppValue(const Value &v) {
  switch (typeOf(v)) {
  case ValueType::Bool:
    return std::get<bool>(v) ? "Value(true)" : "Value(false)";
  case ValueType::Int:
    return "Value(int64_t(" + cppInt(std::get<int64_t>(v)) + "))";
  case ValueType::String:
    return "Value(std::string(" + cppStr(std::get<std::string>(v)) + "))";
  case ValueType::StringList:
    return "Value(StringList" + strs(std::get<StringList>(v)) + ")";
  }
  return "";
}

const char *typeEnum(ValueType t) {
  static const char *const names[] = {"ValueType::Bool", "ValueType::Int",
                                      "ValueType::String",
                                      "ValueType::StringList"};
  return names[int(t)];
}

const char *cppType(ValueType t) {
  static const char *const names[] = {"bool", "int64_t", "std::string",
                                      "StringList"};
  return names[int(t)];
}

std::string cppDomain(const Domain &d) {
  switch (d.kind) {
  case Domain::Kind::OneOf:
    return "Domain::oneOf(" + strs(d.values) + ")";
  case Domain::Kind::Range:
    return "Domain::range(" + cppInt(d.lo) + ", " + cppInt(d.hi) + ")";
  case Domain::Kind::PowerOfTwo:
    return "Domain::powerOfTwo()";
  case Domain::Kind::Any:
    return "Domain::any()";
  }
  return "";
}

std::string cppCell(const Cell &c) {
  switch (c.kind) {
  case Cell::Kind::On:
    return "Cell::makeOn(" + cppStr(c.name) + ")";
  case Cell::Kind::Param:
    return "Cell::makeParam(" + cppStr(c.name) + ", " + cppStr(c.param) + ", " +
           cppValue(c.value) + ")";
  case Cell::Kind::Setting:
    return "Cell::makeSetting(" + cppStr(c.name) + ", " + cppValue(c.value) +
           ")";
  case Cell::Kind::Cap:
    return "Cell::makeCap(" + cppStr(c.name) + ", " + cppValue(c.value) + ")";
  }
  return "";
}

const char *header =
    "// Generated by option-gen from the option tables. Do not edit.\n\n";

void emitTables(const TableData &t, raw_ostream &os) {
  static const char *const narrowing[] = {
      "Narrowing::Subset", "Narrowing::ToFalse", "Narrowing::Lower",
      "Narrowing::Fixed"};
  os << header << "const TableData &builtinTables() {\n"
     << "  static const TableData data = [] {\n"
     << "    TableData t;\n"
     << "    t.levelCount = " << t.levelCount << ";\n";
  for (const OptionDecl &o : t.options) {
    std::vector<std::string> params;
    for (const ParamDecl &p : o.params)
      params.push_back("ParamDecl{" + cppStr(p.name) + ", " + typeEnum(p.type) +
                       ", " + cppValue(p.defaultValue) + ", " + cppStr(p.help) +
                       ", " + cppDomain(p.domain) + "}");
    os << "    t.options.push_back(OptionDecl{" << cppStr(o.name) << ", "
       << cppStr(o.help) << ", " << strs(o.implies) << ", "
       << strs(o.requiredCaps) << ", {" << join(params, ", ") << "}});\n";
  }
  for (const SettingDecl &s : t.settings)
    os << "    t.settings.push_back(SettingDecl{" << cppStr(s.name) << ", "
       << typeEnum(s.type) << ", " << cppValue(s.defaultValue) << ", "
       << cppStr(s.help) << ", " << cppDomain(s.domain) << "});\n";
  for (const CapabilityDecl &c : t.capabilities)
    os << "    t.capabilities.push_back(CapabilityDecl{" << cppStr(c.name)
       << ", " << typeEnum(c.type) << ", " << narrowing[int(c.narrowing)]
       << ", " << cppStr(c.consumer) << ", " << cppStr(c.help) << "});\n";
  for (const HardwareDecl &h : t.hardware) {
    os << "    {\n"
       << "      HardwareDecl h{" << cppStr(h.name) << ", "
       << (h.generic ? "true" : "false") << ", " << strs(h.members)
       << ", {}, {}, " << (h.isDefault ? "true" : "false") << "};\n";
    for (const Cell &c : h.base)
      os << "      h.base.push_back(" << cppCell(c) << ");\n";
    for (const std::vector<Cell> &row : h.levels) {
      std::vector<std::string> cs;
      for (const Cell &c : row)
        cs.push_back(cppCell(c));
      os << "      h.levels.push_back({" << join(cs, ", ") << "});\n";
    }
    os << "      t.hardware.push_back(std::move(h));\n"
       << "    }\n";
  }
  os << "    return t;\n  }();\n  return data;\n}\n";
}

void emitKeys(const std::vector<KeyDecl> &keys, raw_ostream &os) {
  os << header
     << "// Made from the option, setting and capability declarations only: "
        "the\n"
     << "// hardware table and the optimisation levels contribute nothing "
        "here, so\n"
     << "// no key can name a hardware target or an optimisation level.\n"
     << "#pragma once\n\n#include \"hip/Options/OptionSet.h\"\n\nnamespace "
        "hip::options::keys {\n\n";
  for (const KeyDecl &k : keys)
    if (k.kind == KeyDecl::Kind::Option)
      os << "/// " << comment(k.help) << "\n"
         << "inline const OptionKey " << k.identifier << "{" << cppStr(k.name)
         << "};\n";
    else if (k.kind == KeyDecl::Kind::Param)
      os << "/// " << comment(k.help) << "\n"
         << "inline const ParamKey<" << cppType(k.type) << "> " << k.identifier
         << "{" << cppStr(k.name) << ", " << cppStr(k.param) << "};\n";
  os << "\n";
  for (const KeyDecl &k : keys)
    if (k.kind == KeyDecl::Kind::Setting)
      os << "/// " << comment(k.help) << "\n"
         << "inline const SettingKey<" << cppType(k.type) << "> "
         << k.identifier << "{" << cppStr(k.name) << "};\n";
  os << "\n";
  for (const KeyDecl &k : keys)
    if (k.kind == KeyDecl::Kind::Capability)
      os << "/// " << comment(k.help) << " Consumer: " << comment(k.consumer)
         << "\n"
         << "inline const CapabilityKey<" << cppType(k.type) << "> "
         << k.identifier << "{" << cppStr(k.name) << "};\n";
  os << "\n} // namespace hip::options::keys\n";
}

void write(StringRef path, function_ref<void(raw_ostream &)> emit) {
  std::error_code ec;
  raw_fd_ostream os(path, ec);
  if (ec) {
    errs() << path << ": " << ec.message() << "\n";
    std::exit(1);
  }
  emit(os);
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    errs() << "usage: option-gen <TablesData.inc> <Keys.h> <hardware.yaml> "
              "<entry.yaml>...\n";
    return 2;
  }
  Reader reader;
  for (int i = 4; i < argc; ++i)
    reader.read(argv[i], [&](const Y *n) { reader.entry(n); });
  reader.read(argv[3], [&](const Y *n) { reader.hardware(n); });

  BuiltTables built;
  if (std::optional<TableError> err = buildTables(reader.raw, built)) {
    if (err->where == noSource)
      errs() << "error: " << err->message << "\n";
    else
      reader.sm.PrintMessage(reader.sources[err->where], SourceMgr::DK_Error,
                             err->message);
    return 1;
  }
  write(argv[1], [&](raw_ostream &os) { emitTables(built.data, os); });
  write(argv[2], [&](raw_ostream &os) { emitKeys(built.keys, os); });
  return 0;
}
