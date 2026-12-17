/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <chrono>
#include <filesystem>
#include <gtest/gtest.h>
#include <nvlstm_inf/util.h>
#include <thread>
#include <vector>

#include "test_helpers.h"

using namespace nvidia::quant::lowlat_infer::util;

TEST(UtilTest, StateCheck) {
  EXPECT_NO_THROW(StateCheck(true));
  EXPECT_THROW(StateCheck(false), std::runtime_error);
}

namespace {

// A 5 x 3 row-major array with element (r, c) = 10 r + c + 0.5, saved in `dir`.
std::filesystem::path SaveRowsCols(std::filesystem::path const &dir, std::size_t n_rows, std::size_t n_cols) {
  Vector32 data(n_rows * n_cols);
  for (std::size_t r = 0; r < n_rows; ++r) {
    for (std::size_t c = 0; c < n_cols; ++c) data[r * n_cols + c] = 10.0f * r + c + 0.5f;
  }
  auto path = dir / "rows_cols.npy";
  SaveData(path.c_str(), ShapeVector{n_rows, n_cols}, data);
  return path;
}

}  // namespace

TEST(UtilTest, LoadData) {
  ShapeVector shape;
  EXPECT_ANY_THROW(LoadData("not_existing.npy", &shape));
  nvidia::quant::lowlat_infer::test::TempDir const tmp;
  auto constexpr n_rows = 5;
  auto constexpr n_cols = 3;
  auto const path = SaveRowsCols(tmp.Path(), n_rows, n_cols);
  auto const data = LoadData(path.c_str(), &shape);
  ASSERT_EQ(shape.size(), 2);
  EXPECT_EQ(shape[0], n_rows);
  EXPECT_EQ(shape[1], n_cols);
  ASSERT_EQ(data.size(), n_rows * n_cols);
  // row major layout
  for (std::size_t r = 0; r < n_rows; ++r) {
    for (std::size_t c = 0; c < n_cols; ++c) EXPECT_EQ(data[r * n_cols + c], 10.0f * r + c + 0.5f) << r << "," << c;
  }
}

TEST(UtilTest, Tensor32) {
  nvidia::quant::lowlat_infer::test::TempDir const tmp;
  auto constexpr n_rows = 5;
  auto constexpr n_cols = 3;
  auto const path = SaveRowsCols(tmp.Path(), n_rows, n_cols);
  auto tensor = Tensor32::Load(path.c_str());
  auto &shape = tensor.Shape();
  ASSERT_EQ(shape.size(), 2);
  EXPECT_EQ(shape[0], n_rows);
  EXPECT_EQ(shape[1], n_cols);
  ASSERT_EQ(tensor.Data().size(), n_rows * n_cols);
  EXPECT_EQ(tensor.Data()[1 * n_cols + 2], 12.5f);
}

TEST(UtilTest, RandomSampler) {
  std::uint64_t constexpr seed{100};
  RandomSampler seq{seed, 1, 48000};

  EXPECT_EQ(seq.Size(), 48000);

  // See Random Sequence implementation in util.h
  std::array expected_samples = {
      108,
      28237,
      35357,
      2531,
      36649,
      7616,
      602,
      9544,
  };

  for (std::size_t i = 0; i < expected_samples.size(); ++i) {
    EXPECT_EQ(seq.Next(), expected_samples[i]);
  }
  seq.Reset();
  for (std::size_t i = 0; i < expected_samples.size(); ++i) {
    EXPECT_EQ(seq.Next(), expected_samples[i]);
  }
}

TEST(UtilTest, EnsureCapacity) {
  std::size_t constexpr size_init = 31;
  std::vector<int> x(size_init, 1);
  EXPECT_EQ(x.size(), size_init);
  EXPECT_EQ(x.capacity(), size_init);
  auto constexpr capacity = size_init + size_init / 2;
  EnsureCapacity(x, capacity);
  EXPECT_EQ(x.capacity(), 2 * size_init);
  EXPECT_EQ(x.size(), size_init);
}

TEST(UtilTest, MakeVector) {
  EXPECT_EQ(MakeVector(1).size(), 1);
  EXPECT_EQ(MakeVector(1, 2, 3, 4).size(), 4);
  EXPECT_EQ(MakeVector(1, 2, 3, 4).at(3), 4);
  EXPECT_EQ(MakeVector(Tensor32{}).size(), 1);
  EXPECT_EQ(MakeVector(Tensor32{}, Tensor32{}).size(), 2);
}

TEST(UtilTest, SingleProducerSingleConsumer) {
  SingleProducerSingleConsumer spsc{0, 0};
  EXPECT_TRUE(spsc.IsLockFree());
  EXPECT_FALSE(spsc.CanProduce());
  EXPECT_FALSE(spsc.CanConsume());
  EXPECT_FALSE(spsc.TryProduce());
  EXPECT_FALSE(spsc.TryConsume());
  spsc.NotifyConsumed();
  EXPECT_TRUE(spsc.TryProduce());
  EXPECT_FALSE(spsc.TryProduce());
  spsc.NotifyProduced();
  EXPECT_TRUE(spsc.TryConsume());
  EXPECT_FALSE(spsc.TryConsume());
}

TEST(UtilTest, SemaphoreTryAcquireWhileReleased) {
  // One thread releases while this one takes the tokens: once can_acquire() holds, try_acquire() must succeed, since
  // nothing else takes them. Reap() relies on this with a reaper thread and several models per instance.
  Semaphore semaphore{0};
  unsigned int constexpr kTokens = 1'000'000;
  std::thread releaser{[&semaphore] {
    for (unsigned int i = 0; i < kTokens; ++i) semaphore.release();
  }};
  unsigned int taken = 0;
  unsigned int failed = 0;
  // bounded: a try_acquire() that never succeeds fails the test instead of hanging it
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{60};
  while (taken < kTokens && std::chrono::steady_clock::now() < deadline) {
    if (semaphore.can_acquire()) {
      if (semaphore.try_acquire()) {
        ++taken;
      } else {
        ++failed;
      }
    }
  }
  releaser.join();
  EXPECT_EQ(taken, kTokens);
  EXPECT_EQ(failed, 0u);
}

TEST(UtilTest, ClockResolution) {
  auto constexpr iterations = 1'000;
  auto min_resolution = Clock::duration::max();

  auto time_0 = Clock::now();
  for (std::size_t i = 0; i < iterations; ++i) {
    auto const time_1 = Clock::now();
    auto const diff = time_1 - time_0;
    if (Clock::duration::zero() < diff && diff < min_resolution) {
      min_resolution = diff;
    }
    time_0 = time_1;
  }
  EXPECT_LE(std::chrono::duration_cast<std::chrono::nanoseconds>(min_resolution).count(), 30);
}

TEST(UtilTest, Affinity) {
  auto constexpr thread_current = 0;
  auto cpu_set_orig = GetAffinity(thread_current);
  ASSERT_GE(cpu_set_orig.size(), 1);
  // a CPU the thread may run on: CPU 0 can be outside the allowed set (e.g. a Slurm job's cpuset)
  CpuSet cpu_set_temp{cpu_set_orig.front()};
  SetAffinity(thread_current, cpu_set_temp);
  auto cpu_set_test = GetAffinity(thread_current);
  EXPECT_EQ(cpu_set_test, cpu_set_temp);
  SetAffinity(thread_current, cpu_set_orig);
  cpu_set_test = GetAffinity(thread_current);
  EXPECT_EQ(cpu_set_test, cpu_set_orig);
}
