/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Helpers for tests that make their own inputs instead of reading the model resources.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <nvlstm_inf/util.h>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace nvidia::quant::lowlat_infer::test {

// A fresh directory under the system temp directory, removed with everything in it on destruction.
class TempDir {
 public:
  TempDir() {
    auto name = (std::filesystem::temp_directory_path() / "nvlstm_test_XXXXXX").string();
    if (mkdtemp(name.data()) == nullptr) throw std::runtime_error("mkdtemp failed");
    path_ = name;
  }
  TempDir(TempDir const &) = delete;
  TempDir &operator=(TempDir const &) = delete;
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] std::filesystem::path const &Path() const { return path_; }

 private:
  std::filesystem::path path_;
};

// LSTM model sizes, as in a model directory's input_size.npy and weight shapes.
struct ModelSizes {
  std::size_t num_steps;
  std::size_t num_features;
  std::size_t num_units;
  std::size_t num_layers;
};

// Writes a model directory in the layout ModelDef reads (input_size.npy, lstm_<l>_W/_R/_B.npy, mul.npy, add.npy).
// With `zeros` all weights are 0; otherwise every array holds distinct values: element k of an array is
// `base + k`, with base = 1000 * (array number), so a loaded array can be checked element by element.
inline void WriteModel(std::filesystem::path const &dir, ModelSizes const &sizes, float bias, bool zeros) {
  std::filesystem::create_directories(dir);

  std::vector<std::int32_t> const input_size{
      static_cast<std::int32_t>(sizes.num_steps), static_cast<std::int32_t>(sizes.num_features)};
  util::SaveData((dir / "input_size.npy").c_str(), util::ShapeVector{2}, input_size);

  float base = 0.0f;
  auto save = [&](std::string const &name, util::ShapeVector const &shape) {
    std::size_t n = 1;
    for (auto d : shape) n *= d;
    util::Vector32 data(n, 0.0f);
    if (!zeros) {
      for (std::size_t k = 0; k < n; ++k) data[k] = base + static_cast<float>(k);
    }
    base += 1000.0f;
    util::SaveData((dir / name).c_str(), shape, data);
  };

  auto const gates = 4 * sizes.num_units;
  for (std::size_t l = 0; l < sizes.num_layers; ++l) {
    auto const num_input = l == 0 ? sizes.num_features : sizes.num_units;
    auto const prefix = "lstm_" + std::to_string(l);
    save(prefix + "_W.npy", {1, gates, num_input});
    save(prefix + "_R.npy", {1, gates, sizes.num_units});
    save(prefix + "_B.npy", {1, 2 * gates});
  }
  save("mul.npy", {sizes.num_units, 1});
  util::SaveData((dir / "add.npy").c_str(), util::ShapeVector{1}, util::Vector32{bias});
}

// Passes on the indices of another sampler and records them, so a test can check what was done with exactly the
// samples that were drawn, whatever the sampler, its seed or the standard library's distributions give.
class RecordingSampler final : public util::DataSampler {
 public:
  RecordingSampler(std::unique_ptr<util::DataSampler> sampler, std::shared_ptr<std::vector<std::uint64_t>> record)
      : sampler_{std::move(sampler)}, record_{std::move(record)} {}

  [[nodiscard]] std::uint64_t Next() override {
    auto const index = sampler_->Next();
    record_->push_back(index);
    return index;
  }

  [[nodiscard]] std::size_t Size() const override { return sampler_->Size(); }

  void Reset() override { sampler_->Reset(); }

 private:
  std::unique_ptr<util::DataSampler> sampler_;
  std::shared_ptr<std::vector<std::uint64_t>> record_;
};

}  // namespace nvidia::quant::lowlat_infer::test
