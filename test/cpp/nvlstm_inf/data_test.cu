/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <algorithm>
#include <array>
#include <filesystem>
#include <gtest/gtest.h>
#include <nvlstm_inf/DataIterator.h>
#include <nvlstm_inf/cuda_helpers.cuh>
#include <nvlstm_inf/util.h>
#include <vector>

#include "test_helpers.h"

using namespace nvidia::quant::lowlat_infer;

class DataTest : public ::testing::Test {
 public:
  static auto constexpr kNumFeatures = 128;
  static auto constexpr kNumInstances = 16;
  static auto constexpr kNumSamplesUsed = 4096;
  static auto constexpr kNumExcessSamples = 8;
  static auto constexpr kNumRounds = 8;

 protected:
  void SetUp() override {
    device_count_ = cex::DeviceCount();
    // Element (r, f) = r * kNumFeatures + f: every row distinct (exact in float).
    auto constexpr num_rows = kNumSamplesUsed + kNumExcessSamples;
    util::Vector32 values(num_rows * kNumFeatures);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i);
    data_ = util::Tensor32{std::move(values), util::ShapeVector{num_rows, kNumFeatures}};
  }

  void TearDown() override {}

  // A RandomSampler whose indices are recorded in record_.
  std::unique_ptr<util::DataSampler> Sampler() {
    return std::make_unique<test::RecordingSampler>(
        std::make_unique<util::RandomSampler>(41, 1, kNumSamplesUsed), record_);
  }

  // Draws kNumRounds x kNumInstances samples into `output` (kNumInstances rows) and checks after each round that its
  // rows are exactly the data rows of the indices drawn. Returns the indices.
  template <typename Iterator>
  std::vector<std::uint64_t> DrawAndCheck(Iterator &data_iterator, float *output) {
    record_->clear();
    for (std::size_t round = 0; round < kNumRounds; ++round) {
      for (std::uint32_t i = 0; i < kNumInstances; ++i) {
        data_iterator.MemcpyNext(output + i * kNumFeatures);
      }
      EXPECT_EQ(record_->size(), (round + 1) * kNumInstances);
      for (std::uint32_t i = 0; i < kNumInstances; ++i) {
        auto const index = record_->at(round * kNumInstances + i);
        EXPECT_LT(index, kNumSamplesUsed);
        auto const *row = data_.Data().data() + index * kNumFeatures;
        EXPECT_TRUE(std::equal(row, row + kNumFeatures, output + i * kNumFeatures))
            << "round " << round << " instance " << i << " index " << index;
      }
    }
    return *record_;
  }

  int device_count_{};
  util::Tensor32 data_;
  std::shared_ptr<std::vector<std::uint64_t>> record_ = std::make_shared<std::vector<std::uint64_t>>();
};

TEST_F(DataTest, Iterate) {
  DataIterator data_iterator{data_, Sampler()};
  EXPECT_EQ(data_iterator.NumSamples(), kNumSamplesUsed);
  EXPECT_EQ(data_iterator.NumExcessSamples(), kNumExcessSamples);
  EXPECT_EQ(data_iterator.NumFeatures(), kNumFeatures);

  std::vector<float> output(kNumFeatures * kNumInstances, 0.0f);
  auto const first = DrawAndCheck(data_iterator, output.data());
  data_iterator.Reset();
  // After a reset the same samples again.
  EXPECT_EQ(DrawAndCheck(data_iterator, output.data()), first);
}

TEST_F(DataTest, IterateCuda) {
  if (device_count_ == 0) GTEST_SKIP();

  DataIterator data_iterator{data_, Sampler()};
  auto pinned = cex::MallocHost<float>(kNumFeatures * kNumInstances);
  DrawAndCheck(data_iterator, pinned.get());
}

TEST_F(DataTest, IteratePinned) {
  if (device_count_ == 0) GTEST_SKIP();

  DataIterator data_iterator{data_.Reallocate<cex::PinnedAllocator<float>>(), Sampler()};
  auto pinned = cex::MallocHost<float>(kNumFeatures * kNumInstances);
  DrawAndCheck(data_iterator, pinned.get());
}
