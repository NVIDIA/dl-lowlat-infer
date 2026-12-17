/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <gtest/gtest.h>
#include <nvlstm_inf/ModelDef.h>

#include "test_helpers.h"

using namespace nvidia::quant::lowlat_infer;

TEST(ModelDef, Load) {
  // A small model written here (not the model resources): its sizes and values are known.
  test::TempDir const tmp;
  auto constexpr steps = 4;
  auto constexpr features = 5;
  auto constexpr units = 3;
  auto constexpr layers = 2;
  auto constexpr bias = 0.25f;
  auto const path = tmp.Path() / "model";
  test::WriteModel(path, {steps, features, units, layers}, bias, /*zeros=*/false);

  ModelDef model_def{path.c_str()};
  EXPECT_EQ(model_def.NumSteps(), steps);
  EXPECT_EQ(model_def.NumFeatures(), features);
  EXPECT_EQ(model_def.NumLayers(), layers);
  EXPECT_EQ(model_def.NumUnits(), units);

  auto constexpr gates = 4 * units;
  for (std::size_t level = 0; level < layers; ++level) {
    auto const &w = model_def.LstmW().at(level);
    EXPECT_EQ(w.Shape(), util::ShapeVector({1, gates, static_cast<std::size_t>(level == 0 ? features : units)}));
    auto const &r = model_def.LstmR().at(level);
    EXPECT_EQ(r.Shape(), util::ShapeVector({1, gates, units}));
    auto const &b = model_def.LstmB().at(level);
    EXPECT_EQ(b.Shape(), util::ShapeVector({1, 2 * gates}));
    // WriteModel: element k of the (3 level + j)-th array is 1000 (3 level + j) + k (W, R, B per layer).
    auto const base_w = 1000.0f * (3 * level);
    for (std::size_t k = 0; k < w.Data().size(); ++k) ASSERT_EQ(w.Data()[k], base_w + k) << level << " W " << k;
    for (std::size_t k = 0; k < r.Data().size(); ++k)
      ASSERT_EQ(r.Data()[k], base_w + 1000.0f + k) << level << " R " << k;
    for (std::size_t k = 0; k < b.Data().size(); ++k)
      ASSERT_EQ(b.Data()[k], base_w + 2000.0f + k) << level << " B " << k;
  }

  EXPECT_EQ(model_def.MatMul().Shape().at(0), model_def.NumUnits());
  EXPECT_EQ(model_def.MatMul().Shape().at(1), 1);
  EXPECT_TRUE(model_def.HasBias());
  EXPECT_FLOAT_EQ(model_def.Bias(), bias);
  EXPECT_EQ(model_def.NumLstmWeights(), gates * features + gates * units + layers * gates * units + layers * 2 * gates);

  // Gate order i, o, f, c.
  auto constexpr k_in = units * features;  // one gate's W block, first layer
  auto constexpr k_hid = units * units;    // one gate's W block, later layers; one gate's R block
  EXPECT_EQ(model_def.OffsetW('i', true), 0);
  EXPECT_EQ(model_def.OffsetW('i', false), 0);
  EXPECT_EQ(model_def.OffsetW('o', true), k_in);
  EXPECT_EQ(model_def.OffsetW('o', false), k_hid);
  EXPECT_EQ(model_def.OffsetW('f', true), 2 * k_in);
  EXPECT_EQ(model_def.OffsetW('f', false), 2 * k_hid);
  EXPECT_EQ(model_def.OffsetW('c', true), 3 * k_in);
  EXPECT_EQ(model_def.OffsetW('c', false), 3 * k_hid);
  EXPECT_EQ(model_def.OffsetR('i'), 0);
  EXPECT_EQ(model_def.OffsetR('o'), k_hid);
  EXPECT_EQ(model_def.OffsetR('f'), 2 * k_hid);
  EXPECT_EQ(model_def.OffsetR('c'), 3 * k_hid);
  EXPECT_EQ(model_def.OffsetB('i', false), 0);
  EXPECT_EQ(model_def.OffsetB('i', true), 4 * units);
  EXPECT_EQ(model_def.OffsetB('o', false), units);
  EXPECT_EQ(model_def.OffsetB('o', true), 5 * units);
  EXPECT_EQ(model_def.OffsetB('f', false), 2 * units);
  EXPECT_EQ(model_def.OffsetB('f', true), 6 * units);
  EXPECT_EQ(model_def.OffsetB('c', false), 3 * units);
  EXPECT_EQ(model_def.OffsetB('c', true), 7 * units);
}

namespace {

// Zero-weight models with the shapes of the built-in lstm_s, lstm_m and lstm_l: Flops and SerialSolNanos use only
// the step count and the weight shapes.
struct BuiltInShapes {
  test::TempDir tmp;
  ModelDef s;
  ModelDef m;
  ModelDef l;

  static ModelDef Write(test::TempDir const &tmp, char const *name, test::ModelSizes const &sizes) {
    auto const path = tmp.Path() / name;
    test::WriteModel(path, sizes, 0.0f, /*zeros=*/true);
    return ModelDef{path.c_str()};
  }

  BuiltInShapes()
      : s{Write(tmp, "lstm_s", {64, 128, 96, 2})},
        m{Write(tmp, "lstm_m", {96, 192, 160, 3})},
        l{Write(tmp, "lstm_l", {128, 512, 736, 4})} {}
};

}  // namespace

TEST(ModelDef, Flops) {
  BuiltInShapes const models;
  EXPECT_EQ(models.s.Flops(2, 2), 20'717'760);
  EXPECT_EQ(models.m.Flops(2, 2), 122'911'040);
  EXPECT_EQ(models.l.Flops(2, 2), 4'277'044'672);
}

TEST(ModelDef, SerialSolNanos) {
  BuiltInShapes const models;

  auto constexpr gemm = 156000;
  auto constexpr other = 19500;
  auto constexpr cost_activation = 2;
  EXPECT_EQ(static_cast<int>(models.s.SerialSolNanos(gemm, other, cost_activation, cost_activation)), 565);
  EXPECT_EQ(static_cast<int>(models.m.SerialSolNanos(gemm, other, cost_activation, cost_activation)), 3470);
  EXPECT_EQ(static_cast<int>(models.l.SerialSolNanos(gemm, other, cost_activation, cost_activation)), 127272);

  EXPECT_EQ(static_cast<int>(models.s.FlopsPerNanoSol(gemm, other, cost_activation, cost_activation)), 36611);
  EXPECT_EQ(static_cast<int>(models.m.FlopsPerNanoSol(gemm, other, cost_activation, cost_activation)), 35415);
  EXPECT_EQ(static_cast<int>(models.l.FlopsPerNanoSol(gemm, other, cost_activation, cost_activation)), 33605);
}
