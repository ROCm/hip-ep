/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The resolver. Rules (agreed design):
//
//  * Row -1 of the hardware column is always applied: capabilities and
//    hardware parameter defaults. It never turns an option on.
//  * Optimisation levels are cumulative: rows 0..L. A row may turn options on
//    and set parameters; setting a parameter turns its owner on. When two rows
//    set the same parameter, the higher row wins (levels refine).
//  * The user request is a set: +x, -x, x.p=v, cap=v. Contradictions within it
//    are errors (+x with -x, x.p=v with -x, two values for one key).
//  * -x removes exactly x. If an option that stays on implies x, that is an
//    error naming the option: nothing cascades silently. Removing an option
//    that is not on is allowed (the same request works on every hardware
//    target).
//  * Implies is closed transitively. Conflicts are not implemented.
//  * Parameter value: user > level row > row -1 > declared default.
//  * Capabilities: row -1 is an upper bound; a user may narrow, never widen.
//  * Settings always have a value and cannot be removed:
//    user > level row (higher wins) > row -1 > declared default.
//  * Without a named hardware target, resolution starts on `default` and asks
//    the detector only if an enabled option has `requires` capabilities.
//  * The result holds no hardware, no optimisation level and no origins.

#include "Resolver.h"
#include "Tables.h"

#include <algorithm>
#include <deque>
#include <map>
#include <ostream>
#include <set>

namespace hip::options {
namespace detail {

class OptionSetBuilder {
public:
  void enable(const std::string &option) { set_.enabled_.insert(option); }
  void set(const std::string &key, Value value) {
    set_.values_[key] = std::move(value);
  }
  OptionSet take() { return std::move(set_); }

private:
  OptionSet set_;
};

} // namespace detail

namespace {

using detail::Cell;
using detail::HardwareDecl;
using detail::OptionDecl;
using detail::TableData;

std::string paramKey(const std::string &opt, const std::string &param) {
  return opt + "." + param;
}

std::string join(const std::vector<std::string> &items, const char *sep) {
  std::string out;
  for (const std::string &item : items)
    out += (out.empty() ? "" : sep) + item;
  return out;
}

/// The user's request, parsed and checked for contradictions.
struct UserSettings {
  std::set<std::string> on;
  std::set<std::string> off;
  std::map<std::string, Value> params; // "opt.param"
  std::map<std::string, std::string> paramOwner;
  std::map<std::string, Value> caps;
  std::map<std::string, Value> settings;
};

using detail::sameValue; // lists are sets everywhere in the request

/// Parse one value: type, then duplicates in a list, then the domain.
std::optional<Value> parseChecked(ValueType type, const detail::Domain *domain,
                                  const std::string &tok,
                                  const std::string &text,
                                  std::vector<std::string> &errors) {
  std::optional<Value> v = parseValue(type, text);
  if (!v) {
    errors.push_back("'" + tok + "': '" + text + "' is not a valid " +
                     typeName(type));
    return std::nullopt;
  }
  if (type == ValueType::StringList) {
    StringList sorted = std::get<StringList>(*v);
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
      errors.push_back("'" + tok + "': a list names an item twice");
      return std::nullopt;
    }
  }
  if (domain) {
    std::string need = domain->violation(*v);
    if (!need.empty()) {
      errors.push_back("'" + tok + "': '" + text + "' must be " + need);
      return std::nullopt;
    }
  }
  return v;
}

void recordOnce(std::map<std::string, Value> &into, const std::string &key,
                const Value &v, std::vector<std::string> &errors) {
  auto [it, inserted] = into.emplace(key, v);
  if (!inserted && !sameValue(it->second, v))
    errors.push_back("'" + key + "' is set twice with different values");
}

void parseSettings(const TableData &t, const std::vector<std::string> &tokens,
                   UserSettings &u, std::vector<std::string> &errors) {
  auto unknown = [&](const std::string &tok, const std::string &name) {
    errors.push_back("'" + tok + "': unknown option, setting or capability '" +
                     name + "'");
  };

  for (const std::string &tok : tokens) {
    if (tok.empty()) {
      errors.push_back("empty setting");
      continue;
    }
    if (tok[0] == '+' || tok[0] == '-') {
      std::string name = tok.substr(1);
      if (t.setting(name)) {
        errors.push_back("'" + tok + "': '" + name +
                         "' is a setting; it always has a value. Set it with " +
                         name + "=<value>");
        continue;
      }
      if (t.capability(name)) {
        errors.push_back("'" + tok + "': '" + name +
                         "' is a capability; narrow it with " + name +
                         "=<value>");
        continue;
      }
      if (!t.option(name)) {
        unknown(tok, name);
        continue;
      }
      (tok[0] == '+' ? u.on : u.off).insert(name);
      continue;
    }
    size_t eq = tok.find('=');
    if (eq == std::string::npos) {
      errors.push_back("'" + tok +
                       "': expected +option, -option, option.param=value, "
                       "setting=value or capability=value");
      continue;
    }
    std::string key = tok.substr(0, eq), text = tok.substr(eq + 1);
    size_t dot = key.find('.');
    if (dot != std::string::npos) {
      std::string optName = key.substr(0, dot), paramName = key.substr(dot + 1);
      const OptionDecl *opt = t.option(optName);
      if (!opt) {
        if (t.setting(optName) || t.capability(optName))
          errors.push_back("'" + tok + "': only options have parameters; '" +
                           optName + "' is a " +
                           (t.setting(optName) ? "setting" : "capability") +
                           ", set it with " + optName + "=<value>");
        else
          unknown(tok, optName);
        continue;
      }
      const detail::ParamDecl *param = opt->param(paramName);
      if (!param) {
        errors.push_back("'" + tok + "': option '" + optName +
                         "' has no parameter '" + paramName + "'");
        continue;
      }
      std::optional<Value> v =
          parseChecked(param->type, &param->domain, tok, text, errors);
      if (!v)
        continue;
      recordOnce(u.params, key, *v, errors);
      u.paramOwner[key] = optName;
      continue;
    }
    if (const detail::SettingDecl *setting = t.setting(key)) {
      if (std::optional<Value> v =
              parseChecked(setting->type, &setting->domain, tok, text, errors))
        recordOnce(u.settings, key, *v, errors);
      continue;
    }
    const detail::CapabilityDecl *cap = t.capability(key);
    if (!cap) {
      if (t.option(key))
        errors.push_back("'" + tok + "': '" + key + "' is an option; use +" +
                         key + " or -" + key);
      else
        unknown(tok, key);
      continue;
    }
    if (std::optional<Value> v =
            parseChecked(cap->type, nullptr, tok, text, errors))
      recordOnce(u.caps, key, *v, errors);
  }

  for (const std::string &name : u.on)
    if (u.off.count(name))
      errors.push_back("'+" + name + "' and '-" + name +
                       "' contradict each other");
  for (const auto &[key, owner] : u.paramOwner)
    if (u.off.count(owner))
      errors.push_back("'" + key + "' sets a parameter of '-" + owner +
                       "', which is removed");
}

/// Narrowing check for one capability. Returns an error message, or "".
std::string checkNarrowing(const detail::CapabilityDecl &cap, const Value &hw,
                           const Value &user) {
  if (detail::narrows(cap.narrowing, hw, user))
    return "";
  const std::string head = "'" + cap.name + "=" + formatValue(user) + "' ";
  const std::string tail = "; this hardware has " + formatValue(hw) +
                           ". Capabilities can only be narrowed";
  if (cap.narrowing == detail::Narrowing::Fixed)
    return head + "changes a fixed capability" + tail;
  if (cap.narrowing == detail::Narrowing::Subset) {
    const StringList &have = std::get<StringList>(hw);
    std::vector<std::string> extra;
    for (const std::string &item : std::get<StringList>(user))
      if (std::find(have.begin(), have.end(), item) == have.end())
        extra.push_back(item);
    return head + "widens the capability with " + join(extra, ",") + tail;
  }
  return head + "widens the capability" + tail;
}

} // namespace

/// What one resolution against one hardware target produced.
struct Attempt {
  std::vector<std::string> errors;
  std::vector<std::string> notes;
  std::vector<ResolutionReport::Entry> entries;
  std::optional<OptionSet> options;
  /// An enabled option has `requires` capabilities, so the result depends on
  /// which hardware target this really is.
  bool needsCapabilities = false;
};

Attempt resolveOn(const TableData &t, const HardwareDecl &hw, int level,
                  const UserSettings &user) {
  Attempt a;
  const std::string hwOrigin = "hardware target " + hw.name;

  // --- optimisation level rows 0..L ----------------------------------
  std::map<std::string, int> levelOn; // option -> first level
  std::map<std::string, std::pair<Value, int>>
      levelParams; // key -> (value, level)
  std::map<std::string, std::pair<Value, int>> levelSettings;
  for (int k = 0; k <= level; ++k) {
    for (const Cell &c : hw.levels[k]) {
      if (c.kind == Cell::Kind::On) {
        levelOn.emplace(c.name, k);
      } else if (c.kind == Cell::Kind::Param) {
        levelParams[paramKey(c.name, c.param)] = {c.value,
                                                  k}; // higher row wins
        levelOn.emplace(c.name, k); // setting a parameter turns the owner on
      } else if (c.kind == Cell::Kind::Setting) {
        levelSettings[c.name] = {c.value,
                                 k}; // higher row wins; turns nothing on
      }
    }
  }

  // --- roots: everything turned on directly -------------------------------
  std::map<std::string, std::string> roots; // option -> origin
  for (const auto &[name, k] : levelOn)
    roots[name] = "optimisation level " + std::to_string(k);
  for (const auto &[key, owner] : user.paramOwner)
    roots[owner] = "user (" + key + ")";
  for (const std::string &name : user.on)
    roots[name] = "user";

  for (const std::string &name : user.off) {
    auto it = roots.find(name);
    if (it != roots.end()) {
      a.notes.push_back("-" + name + " removes " + name + " (from " +
                        it->second + ")");
      roots.erase(it);
    }
  }

  // --- implies closure ----------------------------------------------------
  // parent[x] is the option that first implied x, for error messages.
  std::map<std::string, std::string> enabled = roots; // option -> origin
  std::map<std::string, std::string> parent;
  std::deque<std::string> work;
  for (const auto &[name, origin] : roots)
    work.push_back(name);
  std::set<std::string> reportedRemoved;
  // The path from the root that turned `name` on down to `name`.
  auto chainTo = [&](const std::string &name) {
    std::vector<std::string> chain{name};
    std::string cur = name;
    while (parent.count(cur))
      chain.push_back(cur = parent[cur]);
    std::reverse(chain.begin(), chain.end());
    return chain;
  };
  while (!work.empty()) {
    std::string name = work.front();
    work.pop_front();
    for (const std::string &implied : t.option(name)->implies) {
      if (user.off.count(implied)) {
        // Walk back to the root that brought `name` in, for an actionable
        // message.
        std::vector<std::string> chain = chainTo(name);
        chain.push_back(implied);
        if (reportedRemoved.insert(chain.front() + "/" + implied).second)
          a.errors.push_back("'-" + implied + "': '" + chain.front() + "' (" +
                             enabled[chain.front()] +
                             ") stays on and implies it via " +
                             join(chain, " -> ") + "; also remove '" +
                             chain.front() + "', or keep '" + implied + "'");
        continue;
      }
      if (enabled.emplace(implied, "implied by " + name).second) {
        parent[implied] = name;
        work.push_back(implied);
      }
    }
  }

  for (const std::string &name : user.off)
    if (!levelOn.count(name) && !enabled.count(name))
      a.notes.push_back("-" + name +
                        ": not on for this hardware target and optimisation "
                        "level; no effect");

  // --- capabilities -------------------------------------------------------
  std::map<std::string, std::pair<Value, std::string>> caps;
  for (const Cell &c : hw.base)
    if (c.kind == Cell::Kind::Cap)
      caps[c.name] = {c.value, hwOrigin};
  for (const auto &[name, value] : user.caps) {
    std::string err =
        checkNarrowing(*t.capability(name), caps.at(name).first, value);
    if (!err.empty()) {
      a.errors.push_back(err);
      continue;
    }
    Value narrowed = value;
    if (typeOf(value) == ValueType::StringList) {
      // Keep the hardware's order: equal sets must serialize equally.
      StringList ordered;
      for (const std::string &item :
           std::get<StringList>(caps.at(name).first)) {
        const StringList &want = std::get<StringList>(value);
        if (std::find(want.begin(), want.end(), item) != want.end())
          ordered.push_back(item);
      }
      narrowed = Value(ordered);
    }
    caps[name] = {narrowed, "user (narrowed from " +
                                formatValue(caps.at(name).first) + ")"};
  }

  // --- requirements ---------------------------------------------------------
  // An option that needs a capability the target lacks is an error, never a
  // silent drop: the user (or a table) asked for something that cannot run.
  for (const OptionDecl &opt : t.options) {
    if (!enabled.count(opt.name))
      continue;
    if (!opt.requiredCaps.empty())
      a.needsCapabilities = true;
    for (const std::string &capName : opt.requiredCaps) {
      const auto &[value, origin] = caps.at(capName);
      if (std::get<bool>(value))
        continue;
      std::vector<std::string> chain = chainTo(opt.name);
      std::string via = chain.size() > 1 ? " via " + join(chain, " -> ") : "";
      a.errors.push_back("'" + opt.name + "' requires capability '" + capName +
                         "', which is false (" + origin + "); '" +
                         chain.front() + "' (" + enabled[chain.front()] +
                         ") turns it on" + via + ". Remove '" + chain.front() +
                         "'");
    }
  }

  if (!a.errors.empty())
    return a;

  // --- assemble -----------------------------------------------------------
  std::map<std::string, Value> hwParams;
  for (const Cell &c : hw.base)
    if (c.kind == Cell::Kind::Param)
      hwParams[paramKey(c.name, c.param)] = c.value;

  detail::OptionSetBuilder builder;
  for (const OptionDecl &opt : t.options) { // declaration order for the report
    auto on = enabled.find(opt.name);
    if (on == enabled.end())
      continue;
    builder.enable(opt.name);
    a.entries.push_back({"+" + opt.name, "", on->second});
    for (const detail::ParamDecl &p : opt.params) {
      std::string key = paramKey(opt.name, p.name);
      Value value = p.defaultValue;
      std::string origin = "default";
      if (auto u = user.params.find(key); u != user.params.end()) {
        value = u->second;
        origin = "user";
      } else if (auto l = levelParams.find(key); l != levelParams.end()) {
        value = l->second.first;
        origin = "optimisation level " + std::to_string(l->second.second);
      } else if (auto h = hwParams.find(key); h != hwParams.end()) {
        value = h->second;
        origin = hwOrigin;
      }
      a.entries.push_back({key, formatValue(value), origin});
      builder.set(key, std::move(value));
    }
  }
  for (const detail::SettingDecl &st : t.settings) {
    Value value = st.defaultValue;
    std::string origin = "default";
    if (auto u = user.settings.find(st.name); u != user.settings.end()) {
      value = u->second;
      origin = "user";
    } else if (auto l = levelSettings.find(st.name); l != levelSettings.end()) {
      value = l->second.first;
      origin = "optimisation level " + std::to_string(l->second.second);
    } else {
      for (const Cell &c : hw.base)
        if (c.kind == Cell::Kind::Setting && c.name == st.name) {
          value = c.value;
          origin = hwOrigin;
        }
    }
    a.entries.push_back({st.name, formatValue(value), origin});
    builder.set(st.name, std::move(value));
  }
  for (const auto &cap : t.capabilities) {
    const auto &[value, origin] = caps.at(cap.name);
    a.entries.push_back({cap.name, formatValue(value), origin});
    builder.set(cap.name, value);
  }

  a.options = builder.take();
  return a;
}

ResolveResult resolve(const CompileRequest &request,
                      const TargetDetector &detector,
                      ResolutionReport *report) {
  const TableData &t = detail::builtinTables();
  ResolveResult result;
  std::vector<std::string> &errors = result.errors;

  const HardwareDecl *named = nullptr;
  if (request.hardware && !(named = t.findHardware(*request.hardware)))
    errors.push_back("unknown hardware target '" + *request.hardware +
                     "' (known: " + join(knownHardware(), ", ") + ")");
  if (request.optimisationLevel < 0 ||
      request.optimisationLevel >= t.levelCount)
    errors.push_back("optimisation level " +
                     std::to_string(request.optimisationLevel) +
                     " is out of range 0.." + std::to_string(t.levelCount - 1));

  UserSettings user;
  parseSettings(t, request.settings, user, errors);

  std::vector<std::string> notes;
  Attempt attempt;
  std::string chip;
  if (errors.empty()) {
    const HardwareDecl *hw = named ? named : t.defaultHardware();
    attempt = resolveOn(t, *hw, request.optimisationLevel, user);
    if (named && !named->isDefault)
      chip = named->name;
    // Detection on demand: a compile that needs no capability must never
    // touch a device. Only an option with `requires` makes the answer depend
    // on the real chip.
    if (!named && attempt.needsCapabilities) {
      std::optional<std::string> detected =
          detector ? detector() : std::nullopt;
      if (!detected) {
        notes.push_back("no hardware target named and none detected; using "
                        "hardware target " +
                        std::string(detail::defaultHardwareName));
      } else if (const HardwareDecl *found = t.findHardware(*detected);
                 found && !found->isDefault) {
        chip = found->name;
        attempt = resolveOn(t, *found, request.optimisationLevel, user);
      } else {
        chip = *detected;
        notes.push_back(
            "detected hardware '" + *detected +
            "' is not in the hardware table; using hardware target " +
            std::string(detail::defaultHardwareName));
      }
    }
    errors = attempt.errors;
    notes.insert(notes.end(), attempt.notes.begin(), attempt.notes.end());
  }

  result.notes = notes;
  if (report) {
    *report = {};
    report->entries = attempt.entries;
    report->notes = notes;
  }
  if (errors.empty())
    result.value =
        ResolvedCompilation{std::move(*attempt.options), CodegenTarget{chip}};
  return result;
}

std::vector<std::string> knownHardware() {
  std::vector<std::string> names;
  for (const HardwareDecl &h : detail::builtinTables().hardware)
    names.push_back(h.name);
  return names;
}

int optimisationLevelCount() { return detail::builtinTables().levelCount; }

void ResolutionReport::print(std::ostream &os) const {
  size_t width = 0;
  for (const Entry &e : entries)
    width = std::max(width,
                     e.key.size() + (e.value.empty() ? 0 : e.value.size() + 1));
  for (const Entry &e : entries) {
    std::string lhs = e.value.empty() ? e.key : e.key + "=" + e.value;
    os << "  " << lhs << std::string(width - lhs.size() + 2, ' ') << "<- "
       << e.origin << "\n";
  }
  for (const std::string &n : notes)
    os << "  note: " << n << "\n";
}

} // namespace hip::options

namespace hip::options::detail {
#include "TablesData.inc"
} // namespace hip::options::detail
