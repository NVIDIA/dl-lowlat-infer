/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#pragma once

// Models and input samplers added from outside this repository, without changing it.
//
// An extension is a source file compiled into nvLstmInf through the CMake option NVLSTMINF_EXTENSION_SOURCES. It
// registers itself during static initialisation, for example:
//
//   namespace nvidia::quant::lowlat_infer {
//   namespace {
//   bool const registered = RegisterModel(
//       "MyModel",
//       {.like = ModelConfig::Algo::SingleStepGemv,
//        .create = [](ModelDef const& def, CudaEnv& env, std::uint32_t batch_size, ModelConfig const& config) {
//          return std::make_unique<MyModel>(env, def, config);
//        }});
//   }  // namespace
//   }  // namespace nvidia::quant::lowlat_infer
//
// and is then selected by name: `--algo=MyModel`, or `--sampler-type=MySampler` for a sampler. A model takes the
// command-line handling, checks and defaults of its `like` algorithm (ModelConfig::algorithm is set to it), and is
// created by its factory instead (ModelConfig::extension holds its name).
//
// The interface an extension builds on is this header, ModelInterface, ModelConfig and util::DataSampler.

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>  // the vector types ModelConfig.cuh uses
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "ModelConfig.cuh"
#include "ModelInterface.h"

namespace nvidia::quant::lowlat_infer {

class CudaEnv;
class ModelDef;
namespace util {
class DataSampler;
}  // namespace util

struct ModelExtension {
  /// The built-in algorithm whose option handling, checks and defaults the extension takes.
  ModelConfig::Algo like;
  /// Creates one model, with the configuration resolved as for `like`.
  std::function<std::unique_ptr<ModelInterface>(
      ModelDef const& model_def, CudaEnv& cuda_env, std::uint32_t batch_size, ModelConfig const& config)>
      create;
};

/// Creates an instance's sampler: the indices of the input rows it reads, as the built-in samplers. `num_rows` is the
/// number of rows an inference may start at: the data's rows, or for a model that reads a full window per inference
/// (not ModelInterface::Sliding()) its window starts, rows - (steps - 1).
using SamplerFactory = std::function<std::unique_ptr<util::DataSampler>(
    std::uint64_t base_seed, std::uint64_t instance, std::size_t num_rows)>;

/// Registers a model or a sampler. Returns true, for use in a static initialiser. Throws std::logic_error for a name
/// already registered, an empty name or an empty factory.
bool RegisterModel(std::string name, ModelExtension extension);
bool RegisterSampler(std::string name, SamplerFactory factory);

/// The registered model or sampler of that name, or nullptr.
[[nodiscard]] ModelExtension const* FindModel(std::string_view name);
[[nodiscard]] SamplerFactory const* FindSampler(std::string_view name);

/// The registered names, sorted.
[[nodiscard]] std::vector<std::string> ModelNames();
[[nodiscard]] std::vector<std::string> SamplerNames();

}  // namespace nvidia::quant::lowlat_infer
