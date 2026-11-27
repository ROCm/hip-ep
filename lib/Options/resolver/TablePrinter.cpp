/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Human-readable views of the tables. These are the answer to "are these
// actually tables?": the hardware x optimisation level grid is one; implies is
// a relation declared per option, shown here as a matrix for review.

#include "Resolver.h"
#include "Tables.h"

#include <algorithm>
#include <ostream>

namespace hip::options {
namespace {

using detail::Cell;

std::string cellText(const Cell &c) {
  switch (c.kind) {
  case Cell::Kind::On:
    return "+" + c.name;
  case Cell::Kind::Param:
    return c.name + "." + c.param + "=" + formatValue(c.value);
  case Cell::Kind::Setting:
  case Cell::Kind::Cap:
    return c.name + "=" + formatValue(c.value);
  }
  return "";
}

void printGrid(std::ostream &os, const std::vector<std::string> &header,
               const std::vector<std::vector<std::vector<std::string>>> &rows,
               bool ruleBetweenRows = true) {
  std::vector<size_t> width(header.size());
  for (size_t c = 0; c < header.size(); ++c) {
    width[c] = header[c].size();
    for (const auto &row : rows)
      for (const std::string &line : row[c])
        width[c] = std::max(width[c], line.size());
  }
  auto rule = [&] {
    for (size_t c = 0; c < header.size(); ++c)
      os << (c ? "-+-" : "") << std::string(width[c], '-');
    os << "\n";
  };
  for (size_t c = 0; c < header.size(); ++c)
    os << (c ? " | " : "") << header[c]
       << std::string(width[c] - header[c].size(), ' ');
  os << "\n";
  rule();
  for (const auto &row : rows) {
    size_t lines = 1;
    for (const auto &cell : row)
      lines = std::max(lines, cell.size());
    for (size_t l = 0; l < lines; ++l) {
      for (size_t c = 0; c < header.size(); ++c) {
        std::string text = l < row[c].size() ? row[c][l] : "";
        os << (c ? " | " : "") << text
           << std::string(width[c] - text.size(), ' ');
      }
      os << "\n";
    }
    if (ruleBetweenRows)
      rule();
  }
}

} // namespace

const char *narrowingName(detail::Narrowing n) {
  switch (n) {
  case detail::Narrowing::Subset:
    return "subset";
  case detail::Narrowing::ToFalse:
    return "to-false";
  case detail::Narrowing::Lower:
    return "lower";
  case detail::Narrowing::Fixed:
    return "fixed";
  }
  return "?";
}

void printHardwareTable(std::ostream &os) {
  const auto &t = detail::builtinTables();

  // Row -1, transposed: one line per hardware, one column per capability and
  // per hardware parameter default. This is the "fact" part of the table.
  std::vector<std::string> keys;
  for (const auto &c : t.capabilities)
    keys.push_back(c.name);
  for (const auto &h : t.hardware)
    for (const Cell &c : h.base)
      if (c.kind != Cell::Kind::Cap) {
        std::string k =
            c.kind == Cell::Kind::Param ? c.name + "." + c.param : c.name;
        if (std::find(keys.begin(), keys.end(), k) == keys.end())
          keys.push_back(k);
      }
  std::vector<std::string> header{"hardware target"};
  header.insert(header.end(), keys.begin(), keys.end());
  std::vector<std::vector<std::vector<std::string>>> rows;
  for (const auto &h : t.hardware) {
    std::vector<std::vector<std::string>> row{
        {h.name + (h.generic ? " *" : "")}};
    for (const std::string &k : keys) {
      std::string text;
      for (const Cell &c : h.base) {
        std::string ck =
            c.kind == Cell::Kind::Param ? c.name + "." + c.param : c.name;
        if (ck == k)
          text = formatValue(c.value);
      }
      row.push_back({text});
    }
    rows.push_back(row);
  }
  os << "Row -1: what the hardware target is (capabilities; parameter and "
        "setting defaults)\n"
        "  * generic target: capabilities derived from its members\n\n";
  printGrid(os, header, rows, /*ruleBetweenRows=*/false);
  for (const auto &h : t.hardware)
    if (h.generic) {
      os << "  " << h.name << " = ";
      for (size_t i = 0; i < h.members.size(); ++i)
        os << (i ? ", " : "") << h.members[i];
      os << "\n";
    }

  // Optimisation levels, transposed: one line per hardware, one column per
  // level.
  header = {"hardware target"};
  for (int k = 0; k < t.levelCount; ++k)
    header.push_back("optimisation level " + std::to_string(k));
  rows.clear();
  for (const auto &h : t.hardware) {
    std::vector<std::vector<std::string>> row{{h.name}};
    for (int k = 0; k < t.levelCount; ++k) {
      std::string text;
      for (const Cell &c : h.levels[k])
        text += (text.empty() ? "" : " ") + cellText(c);
      row.push_back({text});
    }
    rows.push_back(row);
  }
  os << "\nRows 0..: what each optimisation level adds (cumulative)\n\n";
  printGrid(os, header, rows, /*ruleBetweenRows=*/false);
  os << "\nA chip name is also its code-generation target; it is not an "
        "option.\n";
}

void printImpliesTable(std::ostream &os) {
  const auto &t = detail::builtinTables();
  // Transitive closure, so the matrix shows the effect, not just the edges.
  auto closure = [&](const std::string &root) {
    std::vector<std::string> seen, work{root};
    while (!work.empty()) {
      std::string n = work.back();
      work.pop_back();
      for (const std::string &i : t.option(n)->implies)
        if (std::find(seen.begin(), seen.end(), i) == seen.end()) {
          seen.push_back(i);
          work.push_back(i);
        }
    }
    return seen;
  };
  os << "Implies (row turns column on; X = declared, x = transitive)\n\n";
  std::vector<std::string> header{"option"};
  for (size_t i = 1; i <= t.options.size(); ++i)
    header.push_back(std::to_string(i));
  std::vector<std::vector<std::vector<std::string>>> rows;
  for (size_t r = 0; r < t.options.size(); ++r) {
    const auto &o = t.options[r];
    std::vector<std::vector<std::string>> row{
        {std::to_string(r + 1) + " " + o.name}};
    auto all = closure(o.name);
    for (const auto &col : t.options) {
      bool direct = std::find(o.implies.begin(), o.implies.end(), col.name) !=
                    o.implies.end();
      bool any = std::find(all.begin(), all.end(), col.name) != all.end();
      row.push_back({direct ? "X" : any ? "x" : ""});
    }
    rows.push_back(row);
  }
  printGrid(os, header, rows, /*ruleBetweenRows=*/false);
}

void printDeclarations(std::ostream &os) {
  const auto &t = detail::builtinTables();
  os << "Options\n";
  for (const auto &o : t.options) {
    os << "  " << o.name;
    if (!o.implies.empty()) {
      os << "  implies";
      for (const auto &i : o.implies)
        os << " " << i;
    }
    if (!o.requiredCaps.empty()) {
      os << "  requires";
      for (const auto &c : o.requiredCaps)
        os << " " << c;
    }
    os << "\n      " << o.help << "\n";
    for (const auto &p : o.params)
      os << "      ." << p.name << " : " << typeName(p.type) << " = "
         << formatValue(p.defaultValue) << "   " << p.help << "\n";
  }
  os << "Settings (always have a value; cannot be removed)\n";
  for (const auto &st : t.settings)
    os << "  " << st.name << " : " << typeName(st.type) << " = "
       << formatValue(st.defaultValue) << "\n      " << st.help << "\n";
  os << "Capabilities\n";
  for (const auto &c : t.capabilities)
    os << "  " << c.name << " : " << typeName(c.type) << ", narrowing "
       << narrowingName(c.narrowing) << "\n      " << c.help
       << "\n      consumer: " << c.consumer << "\n";
}

} // namespace hip::options
