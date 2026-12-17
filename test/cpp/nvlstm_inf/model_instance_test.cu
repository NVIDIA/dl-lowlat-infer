/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <filesystem>
#include <gtest/gtest.h>
#include <memory>
#include <tuple>
#include <utility>

#include "nvlstm_inf/CudaEnv.cuh"
#include "nvlstm_inf/ModelInstance.cuh"
#include "nvlstm_inf/ModelSingleStep.cuh"
#include "nvlstm_inf/ss_gemv_impl/kernel_traits.h"
#include "test_helpers.h"
#include "test_models.h"

#ifndef TEST_RESOURCES_DIR
#error "Define TEST_RESOURCES_DIR"
#endif

using namespace nvidia::quant::lowlat_infer;

class ModelInstanceTest : public ::testing::Test {
 protected:
  static auto constexpr kMaxCudaEnvs = 8;

  void SetUp() override {
    auto constexpr lenient = true;
    auto constexpr create_stream = true;
    for (std::size_t i = 0; i < kMaxCudaEnvs; ++i) {
      cuda_envs_.push_back(std::make_unique<CudaEnv>(lenient, create_stream));
    }
    device_count_ = cuda_envs_[0]->DeviceCount();
    data_ =
        cex::PinnedTensor32{util::Tensor32::Load(std::filesystem::path(TEST_RESOURCES_DIR) / (test::ModelS() + ".npy"))
                                .Reallocate<cex::PinnedAllocator<float>>()};
  }

  void TearDown() override { cuda_envs_.clear(); }

  std::vector<std::unique_ptr<CudaEnv>> cuda_envs_{};
  cex::PinnedTensor32 data_{};
  int device_count_{};
};

namespace {

// The outputs of a standalone FP32 SingleStep model fed the data rows `indices` in order: output j is the window of
// rows indices[j .. j + num_steps - 1], so it matches output j + num_steps - 1 of a model fed the same rows. This makes
// Loop an integration check of what ModelInstance does with the drawn rows (order, staging, reset), not of the model's
// numbers: the FP32 SingleStep model is checked against the reference outputs in model_test.
std::vector<float> ReferenceOutputs(
    CudaEnv &cuda_env,
    std::filesystem::path const &model_path,
    cex::PinnedTensor32 const &data,
    std::vector<std::uint64_t> const &indices,
    std::size_t count) {
  ModelDef model_def{model_path.c_str()};
  ModelConfig config{};
  config.algorithm = ModelConfig::Algo::SingleStep;
  auto model = std::make_unique<ModelSingleStep<float>>(cuda_env, model_def, 1, config);
  auto const num_steps = model->NumSteps();
  auto const num_features = model_def.NumFeatures();
  EXPECT_GE(indices.size(), count + num_steps - 1);
  if (indices.size() < count + num_steps - 1) return {};

  auto const *rows = data.Data().data();
  util::Tensor32 initial{
      util::Vector32((num_steps - 1) * num_features), util::ShapeVector{num_steps - 1, num_features}};
  for (std::size_t j = 0; j + 1 < num_steps; ++j) {
    std::copy_n(rows + indices[j] * num_features, num_features, initial.Data().data() + j * num_features);
  }
  model->InitX(initial);

  auto input = cex::MallocHost<float const *>(1);
  auto output = cex::MallocHost<float>(1);
  std::vector<float> result;
  for (std::size_t j = 0; j < count; ++j) {
    input[0] = rows + indices[j + num_steps - 1] * num_features;
    model->PreProcess();
    model->Infer(input.get());
    model->Output(output.get());
    model->OutputWait();
    model->PostProcess();
    result.push_back(output[0]);
  }
  return result;
}

}  // namespace

class ModelInstanceParamTest
    : public ModelInstanceTest,
      public ::testing::WithParamInterface<std::tuple<std::uint32_t, bool, ssgemv::Data_kind, float>> {};

TEST_P(ModelInstanceParamTest, Loop) {
  if (device_count_ == 0) GTEST_SKIP();

  auto const batch_size = std::get<0>(GetParam());
  auto constexpr num_models = 1;  // Single-step mode only supports num_models = 1
  auto const stage = std::get<1>(GetParam());
  auto constexpr use_omp = false;

  auto const test_resources_path = std::filesystem::path(TEST_RESOURCES_DIR);
  auto path = test_resources_path / test::ModelS();
  ModelConfig config{};
  config.algorithm = ModelConfig::Algo::SingleStep;
  config.data_type = std::get<2>(GetParam());
  ModelInstance::ModelVector models{};
  for (std::size_t i = 0; i < num_models; ++i) {
    models.push_back(ModelInstance::CreateModel(path, *cuda_envs_[i], batch_size, config));
  }
  // The rows the instance draws are recorded; the expected outputs are computed for exactly those rows.
  auto const record = std::make_shared<std::vector<std::uint64_t>>();
  auto sampler =
      std::make_unique<test::RecordingSampler>(std::make_unique<util::RandomSampler>(41, 1, data_.Shape()[0]), record);
  ModelInstance::AnyDataIterator data{};
  if (config.Type() == ssgemv::DATA_TYPE_FP32) {
    data = std::make_unique<ModelInstance::PinnedDataIterator32>(data_, std::move(sampler));
  } else {
    auto const data16 =
        data_.WithData(cex::FloatToHalf<cex::PinnedAllocator<half>>(data_.Data().data(), data_.Data().size()));
    data = std::make_unique<ModelInstance::PinnedDataIterator16>(data16, std::move(sampler));
  }
  auto const ignore = models[0]->NumSteps() - 1;
  auto const iterations = batch_size << 8;
  auto constexpr reap = false;
  ModelInstance instance{std::move(models), std::move(data), iterations / 2, stage, use_omp, reap};
  EXPECT_FALSE(instance.Running());
  EXPECT_FALSE(instance.Stopping());
  EXPECT_EQ(instance.UseOmp(), use_omp);
  auto const &result = instance.Result();
  EXPECT_EQ(result.Size(), 0);

  // Catches a gross slowdown only: the average step time varies by node and over time; the benchmarks measure latency.
  // batch_size is always 1 in single-step mode.
  double constexpr time_avg_max = 100e-6;

  for (std::size_t k = 0; k < 2; ++k) {
    record->clear();
    instance.Start();
    EXPECT_TRUE(instance.Running());
    EXPECT_FALSE(instance.Stopping());

    std::size_t num_launched{0};

    while (instance.Running()) {
      if (instance.Loop()) {
        num_launched += 1;
      } else {
        instance.Reap();
      }
      if (result.Size() >= iterations - num_models * batch_size) {
        instance.Stop();
      }
    }

    EXPECT_FALSE(instance.Running());
    EXPECT_FALSE(instance.Stopping());
    EXPECT_EQ(result.Size(), iterations);
    EXPECT_EQ(num_launched, iterations / batch_size);

    if (num_models == 1) {
      double time_total{0};
      for (std::size_t i = 0; i < result.Size(); ++i) {
        time_total += InferenceResult::ToFracSeconds(result.TsStop()[i], result.TsStart()[i]);
      }

      auto const time_avg = time_total / static_cast<double>(result.Size());
      EXPECT_LE(time_avg, time_avg_max);
    }

    // Every output with a full window, against the FP32 model on the same rows.
    ASSERT_GT(result.Size(), ignore);
    auto const num_checked = result.Size() - ignore;
    auto const expected = ReferenceOutputs(*cuda_envs_[1], path, data_, *record, num_checked);
    ASSERT_EQ(expected.size(), num_checked);

    auto const precision = std::get<3>(GetParam());
    for (std::size_t i = 0; i < expected.size(); ++i) {
      EXPECT_NEAR(result.Output()[i + ignore], expected[i], precision) << "pass " << k << " output " << i + ignore;
    }
    instance.Reset();
  }
}

INSTANTIATE_TEST_SUITE_P(
    BatchSizeTests,
    ModelInstanceParamTest,
    ::testing::Values(
        std::make_tuple(1u, false, ssgemv::DATA_TYPE_FP32, 5e-6),
        std::make_tuple(1u, true, ssgemv::DATA_TYPE_FP32, 5e-6),
        std::make_tuple(1u, false, ssgemv::DATA_TYPE_FP16, 2e-3),
        std::make_tuple(1u, true, ssgemv::DATA_TYPE_FP16, 2e-3)));

TEST_F(ModelInstanceTest, OpenMpTest) {
  auto constexpr batch_size = 1;  // single-step mode requires batch_size == 1
  auto constexpr stage = true;

  auto const test_resources_path = std::filesystem::path(TEST_RESOURCES_DIR);
  auto path = test_resources_path / test::ModelS();
  ModelConfig config{};
  config.algorithm = ModelConfig::Algo::SingleStep;
  auto model = ModelInstance::CreateModel(path, *cuda_envs_[0], batch_size, config);
  auto data = std::make_unique<DataIterator<cex::PinnedVector32>>(
      data_, std::make_unique<util::RandomSampler>(41, 1, data_.Shape()[0]));
  ModelInstance instance{std::move(model), std::move(data), InferenceResult::kDefaultCapacity, stage};
  // OpenMP is not used with batch_size=1 in single-step mode
  EXPECT_FALSE(instance.UseOmp());
}
