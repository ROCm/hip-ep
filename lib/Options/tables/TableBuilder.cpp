/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The table rules. Each rule has a case in test/test_table_rules.py.
//
// The reader has already checked the shape of the files (required and unknown
// keys); this file checks what the entries mean. A broken rule throws a
// private exception, which buildTables() returns as a TableError; nothing
// escapes this file.

#include "TableBuilder.h"

#include <cctype>
#include <functional>
#include <map>
#include <regex>
#include <set>

namespace hip::options::detail {
namespace {

struct Broken {
  SourceRef where;
  std::string message;
};

[[noreturn]] void fail(SourceRef where, const std::string &message) {
  throw Broken{where, message};
}

bool kebab(const std::string &s) {
  static const std::regex re("^[a-z][a-z0-9]*(-[a-z0-9]+)*$");
  return std::regex_match(s, re);
}

/// A name or value in the option set describes behaviour or capability, never
/// which hardware it is: a chip-like value would let a pass branch on the
/// identity through the option set.
void notIdentity(const std::string &text, const std::string &at,
                 SourceRef where) {
  static const std::regex re("(gfx[0-9]|navi[0-9]|mi[0-9]{3}|rdna|cdna)",
                             std::regex::icase);
  if (std::regex_search(text, re))
    fail(where, at + ": '" + text +
                    "' names a chip or family; the option set describes "
                    "behaviour and capability, never which hardware it is");
}

std::string join(const std::vector<std::string> &items,
                 const std::string &sep) {
  std::string out;
  for (size_t i = 0; i < items.size(); ++i)
    out += (i ? sep : "") + items[i];
  return out;
}

std::string camel(const std::string &name) {
  std::string out;
  bool upper = true;
  for (char c : name) {
    if (c == '-') {
      upper = true;
      continue;
    }
    out += upper ? char(std::toupper(static_cast<unsigned char>(c))) : c;
    upper = false;
  }
  return out;
}

const char *yamlType(ValueType t) {
  static const char *const names[] = {"bool", "int", "str", "list[str]"};
  return names[int(t)];
}

ValueType parseType(const std::string &name, const std::string &at,
                    SourceRef where) {
  for (ValueType t : {ValueType::Bool, ValueType::Int, ValueType::String,
                      ValueType::StringList})
    if (name == yamlType(t))
      return t;
  fail(where, at + ": unknown type '" + name + "' (bool, int, str, list[str])");
}

Value parseText(ValueType type, const std::string &text, const std::string &at,
                SourceRef where) {
  std::optional<Value> v = parseValue(type, text);
  if (!v)
    fail(where, at + ": '" + text + "' is not of type " + yamlType(type));
  if (type == ValueType::StringList) {
    StringList items = std::get<StringList>(*v);
    std::sort(items.begin(), items.end());
    if (std::adjacent_find(items.begin(), items.end()) != items.end())
      fail(where, at + ": duplicate entries in '" + text + "'");
  }
  return *v;
}

void checkDomain(const Domain &d, const Value &v, const std::string &at,
                 SourceRef where) {
  std::string need = d.violation(v);
  if (!need.empty())
    fail(where, at + ": " + formatValue(v) + " is not " + need);
}

/// The value a generic target gets from its members' values; none if the
/// members disagree on a fixed capability.
std::optional<Value> combine(Narrowing rule, const std::vector<Value> &values) {
  switch (rule) {
  case Narrowing::Subset: {
    StringList shared;
    for (const std::string &item : std::get<StringList>(values.front()))
      if (std::all_of(values.begin(), values.end(), [&](const Value &v) {
            const StringList &l = std::get<StringList>(v);
            return std::find(l.begin(), l.end(), item) != l.end();
          }))
        shared.push_back(item);
    return Value(shared);
  }
  case Narrowing::ToFalse:
    return Value(std::all_of(values.begin(), values.end(),
                             [](const Value &v) { return std::get<bool>(v); }));
  case Narrowing::Lower: {
    int64_t m = std::get<int64_t>(values.front());
    for (const Value &v : values)
      m = std::min(m, std::get<int64_t>(v));
    return Value(m);
  }
  case Narrowing::Fixed:
    for (const Value &v : values)
      if (!sameValue(v, values.front()))
        return std::nullopt;
    return values.front();
  }
  return std::nullopt;
}

std::string cellKey(const Cell &c) {
  if (c.kind == Cell::Kind::On)
    return "+" + c.name;
  return c.kind == Cell::Kind::Param ? c.name + "." + c.param : c.name;
}

class Builder {
public:
  explicit Builder(BuiltTables &out) : t(out.data), keys(out.keys) {}

  void run(const RawTables &raw) {
    for (const RawEntry &e : raw.entries)
      claim(e.name, e.kind + " " + e.name, e.where);
    for (const char *kind : {"capability", "setting", "option"})
      for (const RawEntry &e : raw.entries)
        if (e.kind == kind)
          declare(e);
    for (const RawEntry &e : raw.entries)
      for (const std::string &next : e.implies)
        if (!t.option(next))
          fail(e.where,
               "option " + e.name + ": implies unknown option '" + next + "'");
    impliesAcyclic(raw);
    for (const RawHardware &h : raw.hardware)
      hardware(h);
    if (t.hardware.empty())
      fail(noSource, "no hardware declared");
    if (!t.defaultHardware())
      fail(noSource, std::string("no '") + defaultHardwareName +
                         "' hardware target declared");
  }

private:
  TableData &t;
  std::vector<KeyDecl> &keys;
  std::map<std::string, std::string> names; // declared name -> what claimed it
  std::map<std::string, std::string>
      keyOwners; // Keys.h identifier -> what claimed it

  void claim(const std::string &name, const std::string &what,
             SourceRef where) {
    if (!kebab(name))
      fail(where, what + ": name is not kebab-case");
    notIdentity(name, what + ": name", where);
    auto [it, inserted] = names.emplace(name, what);
    if (!inserted)
      fail(where, what + ": name clashes with " + it->second);
  }

  /// Keys.h identifiers are made from names; two names can still make the
  /// same identifier (e.g. `batch-ops` + param `max` vs. `batch-ops-max`).
  void key(KeyDecl k, const std::string &what, SourceRef where) {
    auto [it, inserted] = keyOwners.emplace(k.identifier, what);
    if (!inserted)
      fail(where, what + ": key " + k.identifier + " is also the key of " +
                      it->second);
    keys.push_back(std::move(k));
  }

  Domain domain(const RawDomain &d, ValueType type, const std::string &at,
                SourceRef where) {
    auto need = [&](ValueType want, const char *field) {
      if (type != want)
        fail(where, at + ": " + field + " applies to " + yamlType(want) +
                        ", not " + yamlType(type));
    };
    switch (d.kind) {
    case RawDomain::Kind::Any:
      return Domain::any();
    case RawDomain::Kind::OneOf: {
      need(ValueType::String, "allowed_values");
      std::set<std::string> seen;
      for (const std::string &v : d.values) {
        notIdentity(v, at + ": allowed value", where);
        if (!seen.insert(v).second)
          fail(where, at + ": allowed_values lists '" + v + "' twice");
      }
      if (d.values.empty())
        fail(where, at + ": allowed_values is empty");
      return Domain::oneOf(d.values);
    }
    case RawDomain::Kind::Range:
      need(ValueType::Int, "range");
      if (d.lo > d.hi)
        fail(where, at + ": empty range [" + std::to_string(d.lo) + ", " +
                        std::to_string(d.hi) + "]");
      return Domain::range(d.lo, d.hi);
    case RawDomain::Kind::PowerOfTwo:
      need(ValueType::Int, "power_of_two");
      return Domain::powerOfTwo();
    }
    return Domain::any();
  }

  /// A typed value with a domain: a setting or a parameter.
  std::pair<Value, Domain> typedValue(const std::string &type,
                                      const RawDomain &d,
                                      const std::string &defaultText,
                                      const std::string &at, SourceRef where) {
    ValueType vt = parseType(type, at, where);
    Domain dom = domain(d, vt, at, where);
    notIdentity(defaultText, at + ": default_value", where);
    Value def = parseText(vt, defaultText, at + ": default_value", where);
    checkDomain(dom, def, at + ": default_value", where);
    return {def, dom};
  }

  void declare(const RawEntry &e) {
    std::string what = e.kind + " " + e.name;
    if (e.kind == "capability") {
      ValueType type = parseType(e.type, what, e.where);
      static const std::map<std::string,
                            std::pair<Narrowing, std::set<ValueType>>>
          rules = {{"subset", {Narrowing::Subset, {ValueType::StringList}}},
                   {"to-false", {Narrowing::ToFalse, {ValueType::Bool}}},
                   {"lower", {Narrowing::Lower, {ValueType::Int}}},
                   {"fixed",
                    {Narrowing::Fixed,
                     {ValueType::Bool, ValueType::Int, ValueType::String,
                      ValueType::StringList}}}};
      auto rule = rules.find(e.narrowing);
      if (rule == rules.end())
        fail(e.where, what + ": unknown narrowing '" + e.narrowing +
                          "' (subset, to-false, lower, fixed)");
      if (!rule->second.second.count(type))
        fail(e.where, what + ": narrowing " + e.narrowing +
                          " does not apply to " + yamlType(type));
      if (e.consumer.find_first_not_of(" \t") == std::string::npos)
        fail(e.where, what + ": no consumer; a capability nothing reads does "
                             "not belong here");
      key({KeyDecl::Kind::Capability, camel(e.name), e.name, "", type,
           e.description, e.consumer},
          what, e.where);
      t.capabilities.push_back(
          {e.name, type, rule->second.first, e.consumer, e.description});
    } else if (e.kind == "setting") {
      auto [def, dom] =
          typedValue(e.type, e.domain, e.defaultText, what, e.where);
      key({KeyDecl::Kind::Setting, camel(e.name), e.name, "", typeOf(def),
           e.description, ""},
          what, e.where);
      t.settings.push_back({e.name, typeOf(def), def, e.description, dom});
    } else {
      key({KeyDecl::Kind::Option, camel(e.name), e.name, "", ValueType::Bool,
           e.description, ""},
          what, e.where);
      OptionDecl decl{e.name, e.description, e.implies, {}, {}};
      for (const std::string &cap : e.requires_) {
        const CapabilityDecl *c = t.capability(cap);
        if (!c)
          fail(e.where, what + ": requires unknown capability '" + cap + "'");
        if (c->type != ValueType::Bool)
          fail(e.where,
               what + ": requires " + cap + ", which is not a bool capability");
        decl.requiredCaps.push_back(cap);
      }
      for (const RawParam &p : e.params) {
        std::string at = what + ", param " + p.name;
        if (!kebab(p.name))
          fail(p.where, at + ": name is not kebab-case");
        notIdentity(p.name, at + ": name", p.where);
        if (decl.param(p.name))
          fail(p.where, at + ": declared twice");
        auto [def, dom] =
            typedValue(p.type, p.domain, p.defaultText, at, p.where);
        key({KeyDecl::Kind::Param, camel(e.name) + camel(p.name), e.name,
             p.name, typeOf(def), p.description, ""},
            at, p.where);
        decl.params.push_back({p.name, typeOf(def), def, p.description, dom});
      }
      t.options.push_back(std::move(decl));
    }
  }

  void impliesAcyclic(const RawTables &raw) {
    std::map<std::string, SourceRef> where;
    for (const RawEntry &e : raw.entries)
      where[e.name] = e.where;
    std::map<std::string, int> state; // 1 on the path, 2 done
    std::vector<std::string> path;
    std::function<void(const std::string &)> visit = [&](const std::string &n) {
      if (state[n] == 2)
        return;
      if (state[n] == 1) {
        std::vector<std::string> cycle(std::find(path.begin(), path.end(), n),
                                       path.end());
        cycle.push_back(n);
        fail(where.at(n), "implies cycle: " + join(cycle, " -> "));
      }
      state[n] = 1;
      path.push_back(n);
      for (const std::string &next : t.option(n)->implies)
        visit(next);
      path.pop_back();
      state[n] = 2;
    };
    for (const OptionDecl &o : t.options)
      visit(o.name);
  }

  // --- hardware -------------------------------------------------------------

  /// One request token. `row` is -1 for `is`, else the optimisation level.
  Cell cell(const RawCell &c, int row, const std::string &at) {
    const std::string &text = c.text;
    if (text.empty() || text[0] == '-')
      fail(c.where, at + ": '" + text +
                        "': a table only turns options on; '-option' belongs "
                        "in a request");
    if (text[0] == '+') {
      std::string name = text.substr(1);
      if (!t.option(name))
        fail(c.where, at + ": unknown option '" + name + "'");
      if (row == -1)
        fail(c.where, at + ": '" + text +
                          "': 'is' describes the hardware and never turns an "
                          "option on; use a level");
      return Cell::makeOn(name);
    }
    size_t eq = text.find('=');
    if (eq == std::string::npos)
      fail(c.where, at + ": '" + text +
                        "' is not +option, option.param=value, setting=value "
                        "or capability=value");
    std::string lhs = text.substr(0, eq), value = text.substr(eq + 1);
    std::string here = at + ", " + lhs;
    notIdentity(value, here, c.where);
    if (size_t dot = lhs.find('.'); dot != std::string::npos) {
      const OptionDecl *o = t.option(lhs.substr(0, dot));
      if (!o)
        fail(c.where, at + ": unknown option '" + lhs.substr(0, dot) + "'");
      const ParamDecl *p = o->param(lhs.substr(dot + 1));
      if (!p)
        fail(c.where, at + ": option " + o->name + " has no param '" +
                          lhs.substr(dot + 1) + "'");
      Value v = parseText(p->type, value, here, c.where);
      checkDomain(p->domain, v, here, c.where);
      return Cell::makeParam(o->name, p->name, v);
    }
    if (const SettingDecl *s = t.setting(lhs)) {
      Value v = parseText(s->type, value, here, c.where);
      checkDomain(s->domain, v, here, c.where);
      return Cell::makeSetting(s->name, v);
    }
    if (const CapabilityDecl *cap = t.capability(lhs)) {
      if (row != -1)
        fail(c.where, here + ": capabilities belong in 'is', not in a level");
      return Cell::makeCap(cap->name,
                           parseText(cap->type, value, here, c.where));
    }
    fail(c.where, at + ": unknown setting or capability '" + lhs + "'");
  }

  std::vector<Cell> cells(const std::vector<RawCell> &raw, int row,
                          const std::string &at) {
    std::vector<Cell> out;
    std::set<std::string> seen;
    for (const RawCell &c : raw) {
      out.push_back(cell(c, row, at));
      if (!seen.insert(cellKey(out.back())).second)
        fail(c.where, at + ": " + cellKey(out.back()) + " appears twice");
    }
    return out;
  }

  /// `over` replaces the cells of `into` with the same key.
  static std::vector<Cell> merge(std::vector<Cell> into,
                                 const std::vector<Cell> &over) {
    for (const Cell &c : over) {
      into.erase(std::remove_if(
                     into.begin(), into.end(),
                     [&](const Cell &x) { return cellKey(x) == cellKey(c); }),
                 into.end());
      into.push_back(c);
    }
    return into;
  }

  void hardware(const RawHardware &h) {
    std::string what = "hardware " + h.name;
    // `default` is spelled by its own entry only: a chip or generic target
    // with that name would shadow it in every lookup.
    if (h.name == defaultHardwareName && !h.isDefault)
      fail(h.where, what + ": '" + h.name +
                        "' is reserved for the default hardware target");
    // The default target has no ISA, so its name is not a gfx name.
    static const std::regex gfx("^gfx[0-9a-z]+(-[0-9a-z]+)*$");
    if (!h.isDefault && !std::regex_match(h.name, gfx))
      fail(h.where, what + ": not a gfx target name (the name is the "
                           "code-generation target)");
    if (t.findHardware(h.name))
      fail(h.where, what + ": declared twice");
    HardwareDecl hw{h.name, h.generic, h.members, {}, {}, h.isDefault};
    std::vector<Cell> base = cells(h.base, -1, what + ", family 'is'");
    std::vector<Cell> own = cells(h.own, -1, what + ", 'is'");

    if (!h.generic) {
      hw.base = merge(base, own);
    } else {
      // Capabilities: what all members share, narrowed by the target's own
      // `is`. The family's capabilities do not apply; its defaults do.
      std::vector<const HardwareDecl *> members;
      for (const std::string &m : h.members) {
        const HardwareDecl *member = t.findHardware(m);
        if (!member || member->generic || member->isDefault)
          fail(h.where, what + ": member " + m + " is not a chip");
        members.push_back(member);
      }
      if (members.empty())
        fail(h.where, what + ": no members");
      for (const CapabilityDecl &cap : t.capabilities) {
        std::vector<Value> values;
        for (const HardwareDecl *m : members)
          for (const Cell &c : m->base)
            if (c.kind == Cell::Kind::Cap && c.name == cap.name)
              values.push_back(c.value);
        std::optional<Value> v = combine(cap.narrowing, values);
        if (!v)
          fail(h.where,
               what + ": members disagree on fixed capability " + cap.name);
        hw.base.push_back(Cell::makeCap(cap.name, *v));
      }
      for (const Cell &c : base)
        if (c.kind != Cell::Kind::Cap)
          hw.base.push_back(c);
      for (const Cell &c : own) {
        auto have =
            std::find_if(hw.base.begin(), hw.base.end(), [&](const Cell &x) {
              return cellKey(x) == cellKey(c);
            });
        if (c.kind == Cell::Kind::Cap) {
          Narrowing rule = t.capability(c.name)->narrowing;
          if (!narrows(rule, have->value, c.value))
            fail(h.where, what + ": " + c.name + "=" + formatValue(c.value) +
                              (rule == Narrowing::Fixed
                                   ? " changes a fixed capability"
                                   : " widens what the members share") +
                              " (" + formatValue(have->value) + ")");
        }
        if (have != hw.base.end())
          hw.base.erase(have);
        hw.base.push_back(c);
      }
    }

    // Every hardware target states every capability: adding a capability
    // forces a decision per hardware target instead of a silent default.
    for (const CapabilityDecl &cap : t.capabilities)
      if (std::none_of(hw.base.begin(), hw.base.end(), [&](const Cell &c) {
            return c.kind == Cell::Kind::Cap && c.name == cap.name;
          }))
        fail(h.where, what + ": capability " + cap.name + " is not stated");

    for (size_t k = 0; k < h.levels.size(); ++k)
      hw.levels.push_back(
          cells(h.levels[k], int(k), what + ", level " + std::to_string(k)));
    if (hw.levels.empty())
      fail(h.where,
           what + ": no optimisation levels; at least level 0 is required");
    if (t.hardware.empty())
      t.levelCount = int(hw.levels.size());
    else if (int(hw.levels.size()) != t.levelCount)
      fail(h.where, what + ": " + std::to_string(hw.levels.size()) +
                        " levels, but " + t.hardware.front().name + " has " +
                        std::to_string(t.levelCount));
    levelRequirements(hw, h);
    t.hardware.push_back(std::move(hw));
  }

  /// Every option a level turns on, directly, through a parameter or through
  /// implies, must have its required capabilities on this hardware target.
  void levelRequirements(const HardwareDecl &hw, const RawHardware &raw) {
    std::map<std::string, bool> caps;
    for (const Cell &c : hw.base)
      if (c.kind == Cell::Kind::Cap && typeOf(c.value) == ValueType::Bool)
        caps[c.name] = std::get<bool>(c.value);
    std::set<std::string> on;
    for (size_t k = 0; k < hw.levels.size(); ++k) {
      std::vector<std::pair<std::string, SourceRef>>
          work; // option, the entry turning it on
      for (size_t i = 0; i < hw.levels[k].size(); ++i)
        if (hw.levels[k][i].kind != Cell::Kind::Setting)
          work.push_back({hw.levels[k][i].name, raw.levels[k][i].where});
      while (!work.empty()) {
        auto [n, where] = work.back();
        work.pop_back();
        if (!on.insert(n).second)
          continue;
        const OptionDecl *o = t.option(n);
        for (const std::string &cap : o->requiredCaps)
          if (!caps.at(cap))
            fail(where, "hardware " + hw.name + ", level " + std::to_string(k) +
                            ": " + n + " requires " + cap +
                            ", which this hardware target does not have");
        for (const std::string &next : o->implies)
          work.push_back({next, where});
      }
    }
  }
};

} // namespace

std::optional<TableError> buildTables(const RawTables &raw, BuiltTables &out) {
  out = {};
  try {
    Builder(out).run(raw);
  } catch (const Broken &b) {
    return TableError{b.where, b.message};
  }
  return std::nullopt;
}

} // namespace hip::options::detail
