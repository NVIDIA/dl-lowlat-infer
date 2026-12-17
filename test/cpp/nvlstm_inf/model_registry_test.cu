/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// ModelRegistry.h: models and samplers registered from outside the repository, found by name, and created through
// ModelInstance::CreateModel when ModelConfig::extension names them; a full-window extension model (not sliding) run
// through Benchmark gets every window of the data and none past its end.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <gtest/gtest.h>
#include <memory>
#include <nvlstm_inf/Benchmark.cuh>
#include <nvlstm_inf/CudaEnv.cuh>
#include <nvlstm_inf/ModelConfig.cuh>
#include <nvlstm_inf/ModelDef.h>
#include <nvlstm_inf/ModelInstance.cuh>
#include <nvlstm_inf/ModelRegistry.h>
#include <nvlstm_inf/cuda_helpers.cuh>
#include <nvlstm_inf/util.h>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "test_helpers.h"

#ifndef TEST_RESOURCES_DIR
#error "Define TEST_RESOURCES_DIR"
#endif

using namespace nvidia::quant::lowlat_infer;

namespace {

// A full-window model, as an extension would add one: every inference reads a whole window (steps x features, rows
// j .. j + steps - 1 of the data) and returns the sum of its first column. FP32, CPU only, inline.
class FullWindowSum final : public ModelInterface {
 public:
  explicit FullWindowSum(ModelDef const &def) : ModelInterface{1, def.NumSteps(), def.NumFeatures(), def.NumUnits()} {}

  using ModelInterface::Launch;
  using ModelInterface::Output;

  [[nodiscard]] bool Sliding() const override { return false; }
  [[nodiscard]] bool IsPingPong() const override { return false; }
  [[nodiscard]] std::uint8_t Precision() const override { return 32; }
  void InitX(util::Tensor32 const &) override {}

  void Input(float const *host_in, bool) override { x_ = host_in; }
  void Input(half const *, bool) override { throw std::invalid_argument("FP32 only"); }
  void Input(float const **host_addr) override { x_ = *host_addr; }
  void Input(half const **) override { throw std::invalid_argument("FP32 only"); }
  void StoreInput() override { throw std::logic_error("no clones"); }
  [[nodiscard]] bool InputReady() override { return true; }
  void InputWait() override {}
  void LstmForward() override { out_ = Sum(); }
  void Aggregate() override {}
  void Output(float *host_out, bool, bool) override { *host_out = out_; }
  [[nodiscard]] bool OutputReady() override { return true; }
  void OutputWait() override {}

  Graph Capture(float const *input, float *host_out, bool) override {
    x_ = input;
    x_indirect_ = nullptr;
    host_out_ = host_out;
    return {};
  }
  Graph Capture(half const *, float *, bool) override { throw std::invalid_argument("FP32 only"); }
  Graph Capture(float const **input, float *host_out) override {
    x_indirect_ = input;
    host_out_ = host_out;
    return {};
  }
  Graph Capture(half const **, float *) override { throw std::invalid_argument("FP32 only"); }
  void Launch(Graph &, cudaHostFn_t call_back, void *user_data) override {
    if (x_indirect_ != nullptr) x_ = *x_indirect_;
    *host_out_ = Sum();
    if (call_back != nullptr) call_back(user_data);
  }
  [[nodiscard]] bool Launched() override { return true; }

 private:
  [[nodiscard]] float Sum() const {
    float sum = 0.0f;
    for (std::uint32_t t = 0; t < NumSteps(); ++t) sum += x_[t * NumFeatures()];
    return sum;
  }

  float const *x_ = nullptr;
  float const *const *x_indirect_ = nullptr;
  float *host_out_ = nullptr;
  float out_ = 0.0f;
};

bool const kFullWindowRegistered = RegisterModel(
    "RegistryTestFullWindow",
    {.like = ModelConfig::Algo::SingleStep,
     .create = [](ModelDef const &def, CudaEnv &, std::uint32_t, ModelConfig const &) {
       return std::unique_ptr<ModelInterface>{std::make_unique<FullWindowSum>(def)};
     }});

// Registered during static initialisation, as an extension source does it.
int g_created = 0;
ModelConfig g_seen_config{};

bool const kModelRegistered = RegisterModel(
    "RegistryTestModel",
    {.like = ModelConfig::Algo::SingleStepGemv,
     .create = [](ModelDef const &def, CudaEnv &, std::uint32_t, ModelConfig const &config) {
       ++g_created;
       g_seen_config = config;
       return std::unique_ptr<ModelInterface>{std::make_unique<FullWindowSum>(def)};
     }});

bool const kNullModelRegistered = RegisterModel(
    "RegistryTestNullModel",
    {.like = ModelConfig::Algo::SingleStep,
     .create = [](ModelDef const &, CudaEnv &, std::uint32_t, ModelConfig const &) {
       return std::unique_ptr<ModelInterface>{};
     }});

struct SamplerArgs {
  std::uint64_t base_seed = 0, instance = 0;
  std::size_t num_rows = 0;
};
SamplerArgs g_sampler_args{};

bool const kSamplerRegistered =
    RegisterSampler("RegistryTestSampler", [](std::uint64_t base_seed, std::uint64_t instance, std::size_t num_rows) {
      g_sampler_args = {base_seed, instance, num_rows};
      return std::make_unique<util::RingSampler>(base_seed, instance, num_rows);
    });

bool Contains(std::vector<std::string> const &names, std::string const &name) {
  return std::find(names.begin(), names.end(), name) != names.end();
}

TEST(ModelRegistryTest, FindsWhatWasRegistered) {
  ASSERT_TRUE(kModelRegistered);
  ASSERT_TRUE(kSamplerRegistered);
  auto const *model = FindModel("RegistryTestModel");
  ASSERT_NE(model, nullptr);
  EXPECT_EQ(model->like, ModelConfig::Algo::SingleStepGemv);
  EXPECT_TRUE(Contains(ModelNames(), "RegistryTestModel"));
  EXPECT_EQ(FindModel("NotRegistered"), nullptr);

  auto const *sampler = FindSampler("RegistryTestSampler");
  ASSERT_NE(sampler, nullptr);
  EXPECT_TRUE(Contains(SamplerNames(), "RegistryTestSampler"));
  EXPECT_EQ(FindSampler("NotRegistered"), nullptr);
  auto seq = (*sampler)(42, 0, 10);
  ASSERT_NE(seq, nullptr);
  EXPECT_EQ(seq->Size(), 10u);
  EXPECT_LT(seq->Next(), 10u);
}

TEST(ModelRegistryTest, RejectsDuplicatesAndEmptyEntries) {
  auto const factory = [](ModelDef const &, CudaEnv &, std::uint32_t, ModelConfig const &) {
    return std::unique_ptr<ModelInterface>{};
  };
  EXPECT_THROW(
      RegisterModel("RegistryTestModel", {.like = ModelConfig::Algo::SingleStep, .create = factory}), std::logic_error);
  EXPECT_THROW(RegisterModel("", {.like = ModelConfig::Algo::SingleStep, .create = factory}), std::logic_error);
  EXPECT_THROW(
      RegisterModel("RegistryTestNoFactory", {.like = ModelConfig::Algo::SingleStep, .create = {}}), std::logic_error);
  EXPECT_EQ(FindModel("RegistryTestNoFactory"), nullptr);
  EXPECT_THROW(
      RegisterSampler(
          "RegistryTestSampler",
          [](std::uint64_t, std::uint64_t, std::size_t) { return std::unique_ptr<util::DataSampler>{}; }),
      std::logic_error);
  EXPECT_THROW(RegisterSampler("RegistryTestNoSampler", {}), std::logic_error);
}

TEST(ModelRegistryTest, CreateModelUsesTheExtensionsFactory) {
  if (cex::DeviceCount() == 0) GTEST_SKIP() << "no GPU";
  CudaEnv env{true, true};
  ModelDef const def{(std::filesystem::path(TEST_RESOURCES_DIR) / "lstm_s").c_str()};

  ModelConfig config{};
  config.algorithm = ModelConfig::Algo::SingleStepGemv;
  config.extension = "RegistryTestModel";
  int const before = g_created;
  auto const model = ModelInstance::CreateModel(def, env, 1, config);
  ASSERT_NE(model, nullptr);
  EXPECT_FALSE(model->Sliding());  // the test factory's FullWindowSum
  EXPECT_EQ(g_created, before + 1);
  EXPECT_EQ(g_seen_config.extension, "RegistryTestModel");
  EXPECT_EQ(g_seen_config.algorithm, ModelConfig::Algo::SingleStepGemv);

  config.extension = "NotRegistered";
  EXPECT_THROW(ModelInstance::CreateModel(def, env, 1, config), std::invalid_argument);
  ASSERT_TRUE(kNullModelRegistered);
  config.extension = "RegistryTestNullModel";
  EXPECT_THROW(ModelInstance::CreateModel(def, env, 1, config), std::runtime_error);  // a factory without a model
}

// Benchmark gives a full-window model's sampler, here the registered one (a Ring sampler: all starts, in order), the
// window starts 0 .. rows - steps, so every window lies inside the data. Row r of the data holds r in its first column:
// an output is the sum steps * j + steps * (steps - 1) / 2 of its window's rows j .. j + steps - 1.
TEST(ModelRegistryTest, FullWindowModelGetsEveryWindowInsideTheData) {
  ASSERT_TRUE(kFullWindowRegistered);
  if (cex::DeviceCount() == 0) GTEST_SKIP() << "no GPU";

  std::size_t constexpr kSteps = 4, kFeatures = 3, kRows = 20;
  test::TempDir const dir;
  test::WriteModel(dir.Path() / "model", {kSteps, kFeatures, 8, 1}, 0.0f, true);
  util::Vector32 data(kRows * kFeatures, 0.0f);
  for (std::size_t r = 0; r < kRows; ++r) data[r * kFeatures] = static_cast<float>(r);
  util::SaveData((dir.Path() / "data.npy").c_str(), util::ShapeVector{kRows, kFeatures}, data);

  ModelConfig config{};
  config.algorithm = ModelConfig::Algo::SingleStep;
  config.extension = "RegistryTestFullWindow";
  config.data_type = ssgemv::DATA_TYPE_FP32;
  Benchmark benchmark{
      dir.Path() / "data.npy",
      dir.Path() / "model",
      {42, Benchmark::SamplerType::Extension, "RegistryTestSampler"},
      1,
      1,
      config,
      true,
      false,
      {},
      std::chrono::nanoseconds{0}};
  benchmark.Run(1);
  EXPECT_EQ(g_sampler_args.base_seed, 42u);
  EXPECT_EQ(g_sampler_args.instance, 0u);
  EXPECT_EQ(g_sampler_args.num_rows, kRows - kSteps + 1);  // the window starts, not the rows

  auto const &outputs = benchmark.Result(0).Output();
  ASSERT_GT(outputs.size(), 2 * kRows);
  std::set<std::size_t> starts;
  for (std::size_t k = 0; k < outputs.size(); ++k) {
    double const j = (outputs[k] - kSteps * (kSteps - 1) / 2.0) / kSteps;
    ASSERT_EQ(j, std::floor(j)) << "inference " << k << ": output " << outputs[k] << " is not a window's sum";
    ASSERT_GE(j, 0.0) << "inference " << k;
    ASSERT_LE(j, static_cast<double>(kRows - kSteps)) << "inference " << k << ": the window runs past the data";
    starts.insert(static_cast<std::size_t>(j));
  }
  EXPECT_EQ(starts.size(), kRows - kSteps + 1);  // every window start
}

}  // namespace
