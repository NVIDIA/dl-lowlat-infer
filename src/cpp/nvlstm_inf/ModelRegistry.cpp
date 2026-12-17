/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include "ModelRegistry.h"

#include <map>
#include <stdexcept>

namespace nvidia::quant::lowlat_infer {

namespace {

// Function-local statics: registration runs during other translation units' static initialisation.
std::map<std::string, ModelExtension, std::less<>>& Models() {
  static std::map<std::string, ModelExtension, std::less<>> models;
  return models;
}

std::map<std::string, SamplerFactory, std::less<>>& Samplers() {
  static std::map<std::string, SamplerFactory, std::less<>> samplers;
  return samplers;
}

template <typename T>
bool Register(std::map<std::string, T, std::less<>>& map, std::string name, T value, bool empty, char const* what) {
  if (name.empty()) {
    throw std::logic_error(std::string("register ") + what + ": empty name");
  }
  if (empty) {
    throw std::logic_error(std::string("register ") + what + " " + name + ": empty factory");
  }
  if (!map.emplace(name, std::move(value)).second) {
    throw std::logic_error(std::string("register ") + what + " " + name + ": already registered");
  }
  return true;
}

template <typename T>
T const* Find(std::map<std::string, T, std::less<>> const& map, std::string_view name) {
  auto const found = map.find(name);
  return found == map.end() ? nullptr : &found->second;
}

template <typename T>
std::vector<std::string> Names(std::map<std::string, T, std::less<>> const& map) {
  std::vector<std::string> names;
  names.reserve(map.size());
  for (auto const& [name, value] : map) {
    names.push_back(name);
  }
  return names;
}

}  // namespace

bool RegisterModel(std::string name, ModelExtension extension) {
  bool const empty = !extension.create;
  return Register(Models(), std::move(name), std::move(extension), empty, "model");
}

bool RegisterSampler(std::string name, SamplerFactory factory) {
  bool const empty = !factory;
  return Register(Samplers(), std::move(name), std::move(factory), empty, "sampler");
}

ModelExtension const* FindModel(std::string_view name) { return Find(Models(), name); }
SamplerFactory const* FindSampler(std::string_view name) { return Find(Samplers(), name); }

std::vector<std::string> ModelNames() { return Names(Models()); }
std::vector<std::string> SamplerNames() { return Names(Samplers()); }

}  // namespace nvidia::quant::lowlat_infer
