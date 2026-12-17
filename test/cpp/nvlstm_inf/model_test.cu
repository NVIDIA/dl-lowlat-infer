/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <gtest/gtest.h>
#include <memory>
#include <nvlstm_inf/CudaEnv.cuh>
#include <nvlstm_inf/ModelAsSingleStepGemv.cuh>
#include <nvlstm_inf/ModelSingleStep.cuh>
#include <nvlstm_inf/ModelSingleStepGemv.cuh>
#include <nvlstm_inf/cuda_helpers.cuh>
#include <nvlstm_inf/ss_gemv_impl/gemv_lstm.h>
#include <utility>

#include "test_models.h"

#ifndef TEST_RESOURCES_DIR
#error "Define TEST_RESOURCES_DIR"
#endif

using namespace nvidia::quant::lowlat_infer;

std::vector<float> get_random_vector(size_t vector_size, float max_val = 0.5F) {
  std::vector<float> res(vector_size);
  for (size_t i = 0; i < vector_size; ++i) {
    res[i] = (static_cast<float>(rand()) - static_cast<float>(RAND_MAX) * 0.5F) / RAND_MAX * (max_val / 0.5F);
  }
  return res;
}

class ModelTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto constexpr lenient = true;
    auto constexpr create_stream = true;
    cuda_env_ = std::make_unique<CudaEnv>(lenient, create_stream);
    device_count_ = cuda_env_->DeviceCount();
  }

  void TearDown() override { cuda_env_.reset(); }

  std::unique_ptr<CudaEnv> cuda_env_{};
  int device_count_{};
};

class ModelParamTest : public ModelTest, public ::testing::WithParamInterface<int> {};

TEST_F(ModelTest, Construct) {
  if (device_count_ == 0) GTEST_SKIP();

  auto path = std::filesystem::path(TEST_RESOURCES_DIR) / test::ModelS();
  ASSERT_TRUE(std::filesystem::exists(path));
  ModelDef model_def{path.c_str()};

  ModelSingleStep model{*cuda_env_, model_def, 1};
  EXPECT_EQ(1, model.BatchSize());
  EXPECT_EQ(model_def.NumSteps(), model.NumSteps());
  EXPECT_EQ(model_def.NumFeatures(), model.NumFeatures());
}

namespace {

template <typename TModel>
void TestSingleNeuronOneStep(CudaEnv &cuda_env, bool single_step) {
  if (cuda_env.DeviceCount() == 0) GTEST_SKIP();

  auto constexpr num_steps = 1;
  auto constexpr num_features = 1;
  auto constexpr batch_size = 1;
  util::Tensor32 W{util::Vector32(4, 1.0f), util::ShapeVector{1, 4, 1}};
  util::Tensor32 R{util::Vector32(4, 0.0f), util::ShapeVector{1, 4, 1}};
  util::Tensor32 B{util::Vector32(8, 0.0f), util::ShapeVector{1, 8}};
  util::Tensor32 mat_mul{util::Vector32(1, 1.0f), util::ShapeVector{1, 1}};
  auto constexpr bias = 0.0f;

  ModelDef model_def{
      num_steps,
      num_features,
      util::MakeVector(std::move(W)),
      util::MakeVector(std::move(R)),
      util::MakeVector(std::move(B)),
      std::move(mat_mul),
      bias};

  ModelConfig config{};
  TModel model{cuda_env, model_def, batch_size, config};
  util::Tensor32 const empty{util::Vector32{}, util::ShapeVector{0, num_features}};
  model.InitX(empty);
  auto input = cex::MallocHost<float>(num_features * batch_size);
  input[0.0] = 1.0;
  auto output = cex::MallocHost<float>(batch_size);
  model.Infer(input.get());
  model.Output(output.get());
  EXPECT_NEAR(output[0.0], 0.36960635, 5e-4);

  auto &mW = model_def.LstmW().front();
  std::array const gates{'f', 'i', 'o', 'c'};
  std::array const expected{
      0.369606352935706f,
      0.265666310532337f,
      0.181699742194526f,
      0.0f,
  };
  for (std::size_t i = 0; i < gates.size(); ++i) {
    mW.Data()[model_def.OffsetW(gates[i], true)] = 0;
    TModel mod{cuda_env, model_def, batch_size, config};
    mod.InitX(empty);
    mod.Infer(input.get());
    mod.Output(output.get());
    EXPECT_NEAR(output[0], expected[i], 5e-4);
  }
}
}  // namespace

TEST_F(ModelTest, SingleNeuronOneStepCustom) { TestSingleNeuronOneStep<ModelSingleStep<float>>(*cuda_env_, true); }

namespace {

template <typename TModel>
void TestSingleNeuronTwoSteps(CudaEnv &cuda_env, bool single_step) {
  if (cuda_env.DeviceCount() == 0) GTEST_SKIP();

  auto constexpr num_steps = 2;
  auto constexpr num_features = 1;
  auto constexpr batch_size = 1;
  util::Tensor32 W{util::Vector32(4, 1.0f), util::ShapeVector{1, 4, 1}};
  util::Tensor32 R{util::Vector32(4, 1.0f), util::ShapeVector{1, 4, 1}};
  util::Tensor32 B{util::Vector32(8, 0.0f), util::ShapeVector{1, 8}};
  util::Tensor32 mat_mul{util::Vector32(1, 1.0f), util::ShapeVector{1, 1}};
  auto constexpr bias = 0.0f;

  ModelDef model_def{
      num_steps,
      num_features,
      util::MakeVector(std::move(W)),
      util::MakeVector(std::move(R)),
      util::MakeVector(std::move(B)),
      std::move(mat_mul),
      bias};

  ModelConfig config{};
  TModel model{cuda_env, model_def, batch_size, config};
  util::Tensor32 const initial{util::Vector32{1.0f}, util::ShapeVector{1, num_features}};
  model.InitX(initial);
  auto input = cex::MallocHost<float>(num_features * batch_size);
  input[0] = 1.0;
  auto output = cex::MallocHost<float>(batch_size);
  model.Infer(input.get());
  model.Output(output.get());
  EXPECT_NEAR(output[0], 0.650535223200813f, 5e-4);

  auto &mW = model_def.LstmW().front();
  std::array const gates{'f', 'i', 'o', 'c'};
  std::array const expected{
      0.616978887294079f,
      0.470489276557255f,
      0.315073285722705f,
      0.0f,
  };
  for (std::size_t i = 0; i < gates.size(); ++i) {
    mW.Data()[model_def.OffsetW(gates[i], true)] = 0;
    TModel mod{cuda_env, model_def, batch_size, config};
    mod.InitX(initial);
    mod.Infer(input.get());
    mod.Output(output.get());
    EXPECT_NEAR(output[0], expected[i], 5e-4);
  }
}

}  // namespace

TEST_F(ModelTest, SingleNeuronTwoStepsCustom) { TestSingleNeuronTwoSteps<ModelSingleStep<float>>(*cuda_env_, true); }

namespace {

template <typename TModel>
void TestTwoNeurons(CudaEnv &cuda_env, bool single_step) {
  if (cuda_env.DeviceCount() == 0) GTEST_SKIP();

  auto constexpr num_steps = 1;
  auto constexpr num_features = 2;
  auto constexpr batch_size = 1;
  util::Tensor32 W{util::Vector32(8, 1.0f), util::ShapeVector{1, 4, 2}};
  util::Tensor32 R{util::Vector32(4, 0.0f), util::ShapeVector{1, 4, 1}};
  util::Tensor32 B{util::Vector32(8, 0.0f), util::ShapeVector{1, 8}};
  util::Tensor32 mat_mul{util::Vector32(1, 1.0f), util::ShapeVector{1, 1}};
  auto constexpr bias = 0.0f;

  ModelDef model_def{
      num_steps,
      num_features,
      util::MakeVector(std::move(W)),
      util::MakeVector(std::move(R)),
      util::MakeVector(std::move(B)),
      std::move(mat_mul),
      bias};

  ModelConfig config{};
  TModel model{cuda_env, model_def, batch_size, config};
  util::Tensor32 const empty{util::Vector32{}, util::ShapeVector{0, num_features}};
  model.InitX(empty);
  auto input = cex::MallocHost<float>(num_features * batch_size);
  input[0] = 1.0;
  input[1] = 0.5;
  auto output = cex::MallocHost<float>(batch_size);
  model.Infer(input.get());
  model.Output(output.get());
  EXPECT_NEAR(output[0], 0.51438592253464f, 5e-4);

  auto &mW = model_def.LstmW().front();
  std::array const gates{'f', 'i', 'o', 'c'};
  std::array const expected{
      0.51438592253464f,
      0.346661912489571f,
      0.212006320270365f,
      0.0f,
  };
  for (std::size_t i = 0; i < gates.size(); ++i) {
    size_t offset = model_def.OffsetW(gates[i], true);
    mW.Data()[offset] = 0;
    mW.Data()[offset + 1] = 0;
    TModel mod{cuda_env, model_def, batch_size, config};
    mod.InitX(empty);
    mod.Infer(input.get());
    mod.Output(output.get());
    EXPECT_NEAR(output[0], expected[i], 5e-4);
  }
}

}  // namespace

TEST_F(ModelTest, TwoNeuronsCustom) { TestTwoNeurons<ModelSingleStep<float>>(*cuda_env_, true); }

namespace {

// `name` from test_models.h; its expected outputs (<name>_expected.npy, or <name>_expected_streaming.npy when
// `streaming`) are float64 vectors from test/python/lstm_reference.py.
template <typename ModelT>
void TestLstm(
    std::string const &name,
    CudaEnv &cuda_env,
    std::uint32_t batch_size,
    float abs_error,
    ModelConfig config,
    bool streaming) {
  if (cuda_env.DeviceCount() == 0) GTEST_SKIP();

  auto const test_resources_path = std::filesystem::path(TEST_RESOURCES_DIR);
  auto const data_npy = name + ".npy";
  auto const expected = util::LoadVector<double>(
      test_resources_path / (name + (streaming ? "_expected_streaming.npy" : "_expected.npy")));
  ASSERT_FALSE(expected.empty());
  ModelDef model_def{(test_resources_path / name).c_str()};

  std::unique_ptr<ModelT> model = std::make_unique<ModelT>(cuda_env, model_def, batch_size, config);
  auto const data =
      util::Tensor32::Load(test_resources_path / data_npy).template Reallocate<cex::PinnedAllocator<float>>();

  auto const num_features = model_def.NumFeatures();
  ASSERT_EQ(data.Shape().at(1), num_features);

  auto const num_steps = model->NumSteps();
  auto const init_size = (num_steps - 1) * num_features;

  auto const expected_size = expected.size();
  ASSERT_LE(expected_size, data.Shape().at(0) - num_steps + 1);
  ASSERT_EQ(expected_size % batch_size, 0);
  util::Tensor32 initial{util::Vector32(init_size, NAN), util::ShapeVector{num_steps - 1, num_features}};
  auto const *data_ptr = data.Data().data();
  auto const *data_start = data_ptr + init_size;
  std::copy(data_ptr, data_start, initial.Data().data());
  model->InitX(initial);

  auto input = cex::MallocHost<float const *>(batch_size);
  auto output = cex::MallocHost<float>(batch_size);

  auto const num_batches = expected_size / batch_size;
  for (std::size_t batch = 0; batch < num_batches; ++batch) {
    auto const batch_start = batch * batch_size;
    for (std::size_t i = 0; i < batch_size; ++i) {
      input[i] = data_start + (batch_start + i) * num_features;
    }

    model->PreProcess();
    model->Infer(input.get());
    model->Output(output.get());
    model->OutputWait();
    model->PostProcess();

    for (std::size_t offset = 0; offset < batch_size; ++offset) {
      EXPECT_NEAR(output[offset], expected[batch_start + offset], abs_error)
          << " batch: " << batch << "/" << num_batches << " offset: " << offset << "/" << batch_size;
    }
  }

  model = nullptr;
}

// The persistent FP16 SingleStepGemv model as nvLstmInf configures it for one instance (ModelAsSingleStepGemv: the
// spinning FP16 register kernel of lstm_s, and of lstm_m where its CTAs fit), but without green contexts: the kernel
// and its precompute share the device. The precompute is the cuBLAS one (not --precompute-resident).
ModelConfig PersistentGemvConfig(bool lstm_m) {
  int device = 0;
  CudaCheck(cudaGetDevice(&device));
  cudaDeviceProp props{};
  CudaCheck(cudaGetDeviceProperties(&props, device));
  ModelConfig config{};
  config.algorithm = ModelConfig::Algo::SingleStepGemv;
  config.data_type = ssgemv::DATA_TYPE_FP16;
  config.max_shared_mem_per_block = props.sharedMemPerBlockOptin;
  config.sm_count = props.multiProcessorCount;
  config.sm_arch = props.major * 100 + props.minor * 10;
  config.use_cublas_lt = true;
  config.as_supported = true;
  config.precompute_single_stream = true;
#if USE_FP16_REG_KERNELS
  if (lstm_m) config.fp16_reg_m = ssgemv::verify_lstm_m_fp16_reg_occupancy_reqs(1);
#else
  (void)lstm_m;
#endif
  return config;
}

// As TestLstm, for a model driven step by step as ModelInstance drives it (the persistent models): Reset and Capture
// once, then per step PreProcess, Launch, PostLaunch, the output, PostProcess, and Finalize at the end. The model
// starts from its reset state, so the output of step j + num_steps - 1 is the full window of rows j .. j + num_steps
// - 1. Every wait has a deadline, so a model that stops answering fails the test instead of hanging it.
template <typename ModelT>
void TestLstmStepped(std::string const &name, CudaEnv &cuda_env, float abs_error, ModelConfig const &config) {
  auto const test_resources_path = std::filesystem::path(TEST_RESOURCES_DIR);
  ModelDef const model_def{(test_resources_path / name).c_str()};
  auto const data_npy = name + ".npy";
  auto const expected = util::LoadVector<double>(test_resources_path / (name + "_expected.npy"));
  ASSERT_FALSE(expected.empty());
  auto const data = util::Tensor32::Load(test_resources_path / data_npy);
  auto const num_features = model_def.NumFeatures();
  ASSERT_EQ(data.Shape().at(1), num_features);
  auto const data16 = cex::FloatToHalf<cex::PinnedAllocator<half>>(data.Data().data(), data.Data().size());

  auto model_ptr = std::make_unique<ModelT>(cuda_env, model_def, 1, config);
  ModelInterface *const model = model_ptr.get();  // called through the interface, as ModelInstance does
  auto const num_steps = model->NumSteps();
  auto const num_inferences = expected.size() + num_steps - 1;
  ASSERT_LE(num_inferences, data.Shape().at(0));

  auto input = cex::MallocHost<half const *>(1);
  auto output = cex::MallocHost<float>(1);
  model->Reset();
  auto graph = model->Capture(input.get(), output.get());

  auto wait = [](auto &&ready, char const *what, std::size_t step) {
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!ready()) {
      if (std::chrono::steady_clock::now() > deadline) {
        ADD_FAILURE() << "no " << what << " at step " << step;
        return false;
      }
    }
    return true;
  };

  for (std::size_t step = 0; step < num_inferences; ++step) {
    model->PreProcess();
    if (!wait([&] { return model->PreProcessReady(); }, "preprocess", step)) break;
    input[0] = data16.data() + step * num_features;
    model->Launch(graph);
    model->PostLaunch();
    if (!wait([&] { return model->OutputReady(); }, "output", step)) break;
    if (step + 1 >= num_steps) {
      auto const j = step + 1 - num_steps;
      EXPECT_NEAR(output[0], expected[j], abs_error) << " step: " << step << " window: " << j;
    }
    model->PostProcess();
    if (!wait([&] { return model->PostProcessReady(); }, "postprocess", step)) break;
  }
  // Stops the kernel and joins the model's thread; after a stall it may wait for ever, which the test's ctest TIMEOUT
  // (CMakeLists.txt) ends.
  model->Finalize();
}

}  // namespace

TEST_F(ModelTest, InferenceLstmSFloatSingleStep) {
  ModelConfig config{};
  config.pre_compute = false;
  TestLstm<ModelSingleStep<float>>(test::ModelS(), *cuda_env_, 1, 4e-4, config, false);
  config.pre_compute = true;
  TestLstm<ModelSingleStep<float>>(test::ModelS(), *cuda_env_, 1, 4e-4, config, false);
}

TEST_F(ModelTest, InferenceLstmSHalfSingleStep) {
  ModelConfig config{};
  config.pre_compute = false;
  TestLstm<ModelSingleStep<half>>(test::ModelS(), *cuda_env_, 1, 2e-3, config, false);
  config.pre_compute = true;
  TestLstm<ModelSingleStep<half>>(test::ModelS(), *cuda_env_, 1, 2e-3, config, false);
}

TEST_F(ModelTest, InferenceLstmSFloatSingleStepStreaming) {
  ModelConfig config{.algorithm = ModelConfig::Algo::SingleStepStreaming};
  config.pre_compute = false;
  TestLstm<ModelSingleStep<float>>(test::ModelS(), *cuda_env_, 1, 4e-4, config, true);
  config.pre_compute = true;
  TestLstm<ModelSingleStep<float>>(test::ModelS(), *cuda_env_, 1, 4e-4, config, true);
}

TEST_F(ModelTest, InferenceLstmSHalfSingleStepStreaming) {
  ModelConfig config{.algorithm = ModelConfig::Algo::SingleStepStreaming};
  config.pre_compute = false;
  TestLstm<ModelSingleStep<half>>(test::ModelS(), *cuda_env_, 1, 2e-3, config, true);
  config.pre_compute = true;
  TestLstm<ModelSingleStep<half>>(test::ModelS(), *cuda_env_, 1, 2e-3, config, true);
}

TEST_F(ModelTest, InferenceLstmMFloatSingleStepTest) {
  ModelConfig config{.algorithm = ModelConfig::Algo::SingleStep};
  config.pre_compute = false;
  TestLstm<ModelSingleStep<float>>(test::ModelM(), *cuda_env_, 1, 4e-4, config, false);
  config.pre_compute = true;
  TestLstm<ModelSingleStep<float>>(test::ModelM(), *cuda_env_, 1, 4e-4, config, false);
}

TEST_F(ModelTest, InferenceLstmMHalfSingleStepTest) {
  ModelConfig config{.algorithm = ModelConfig::Algo::SingleStep};
  config.pre_compute = false;
  TestLstm<ModelSingleStep<half>>(test::ModelM(), *cuda_env_, 1, 2e-3, config, false);
  config.pre_compute = true;
  TestLstm<ModelSingleStep<half>>(test::ModelM(), *cuda_env_, 1, 2e-3, config, false);
}

TEST_F(ModelTest, InferenceLstmMFloatSingleStepStreaming) {
  ModelConfig config{.algorithm = ModelConfig::Algo::SingleStepStreaming};
  config.pre_compute = false;
  TestLstm<ModelSingleStep<float>>(test::ModelM(), *cuda_env_, 1, 4e-4, config, true);
  config.pre_compute = true;
  TestLstm<ModelSingleStep<float>>(test::ModelM(), *cuda_env_, 1, 4e-4, config, true);
}

TEST_F(ModelTest, InferenceLstmMHalfSingleStepStreaming) {
  ModelConfig config{.algorithm = ModelConfig::Algo::SingleStepStreaming};
  config.pre_compute = false;
  TestLstm<ModelSingleStep<half>>(test::ModelM(), *cuda_env_, 1, 2e-3, config, true);
  config.pre_compute = true;
  TestLstm<ModelSingleStep<half>>(test::ModelM(), *cuda_env_, 1, 2e-3, config, true);
}

TEST_F(ModelTest, InferenceLstmSHalfSingleStepGemv) {
  if (device_count_ == 0) GTEST_SKIP();
  TestLstmStepped<ModelAsSingleStepGemv<half>>(test::ModelS(), *cuda_env_, 2e-3, PersistentGemvConfig(false));
}

TEST_F(ModelTest, InferenceLstmMHalfSingleStepGemv) {
  if (device_count_ == 0) GTEST_SKIP();
  auto const config = PersistentGemvConfig(true);
  if (!config.fp16_reg_m) GTEST_SKIP() << "lstm_m's FP16 register kernel does not fit this device";
  TestLstmStepped<ModelAsSingleStepGemv<half>>(test::ModelM(), *cuda_env_, 2e-3, config);
}

namespace {

// As nvLstmInf runs one instance: green contexts split the device into the kernel's partition and the rest, where the
// precompute runs.
void TestPersistentGemvGreen(std::string const &model, bool lstm_m) {
  auto const config = PersistentGemvConfig(lstm_m);
  if (lstm_m && !config.fp16_reg_m) GTEST_SKIP() << "lstm_m's FP16 register kernel does not fit this device";
  ModelDef const model_def{(std::filesystem::path(TEST_RESOURCES_DIR) / model).c_str()};
  // The model leaves a green context current, and the test's other CUDA objects (the fixture's stream) live in this
  // one: it is made current again on every way out (also when the test throws), before the green contexts go.
  CUcontext current{};
  CuCheck(cuCtxGetCurrent(&current));
  auto contexts = CreateGreenContexts(
      model_def.NumUnits(),
      1,
      config.sm_arch,
      0,
      nullptr,
      /*use_precompute_green_context=*/true,
      false,
      config.fp16_reg_m);
  struct RestoreContext {
    CUcontext context;
    ~RestoreContext() { cuCtxSetCurrent(context); }  // destroyed before `contexts`, after `cuda_env`
  } const restore{current};
  CudaEnv cuda_env{false, true, false, contexts.front(), contexts.back()};
  TestLstmStepped<ModelAsSingleStepGemv<half>>(model, cuda_env, 2e-3, config);
}

}  // namespace

TEST_F(ModelTest, InferenceLstmSHalfSingleStepGemvGreenContexts) {
  if (device_count_ == 0) GTEST_SKIP();
  TestPersistentGemvGreen(test::ModelS(), false);
}

TEST_F(ModelTest, InferenceLstmMHalfSingleStepGemvGreenContexts) {
  if (device_count_ == 0) GTEST_SKIP();
  TestPersistentGemvGreen(test::ModelM(), true);
}

namespace {
// See test/notebooks/ONNX.ipynb
std::array constexpr kExpectedC{
    -0.0197785, -0.0202075, -0.0200616, -0.0194115, -0.0185995, -0.0178914, -0.0174725, -0.0175070,
    -0.0175531, -0.0173837, -0.0171293, -0.0169771, -0.0169815, -0.0171627, -0.0171808, -0.0170669,
    -0.0171679, -0.0173488, -0.0173738, -0.0176342, -0.0180601, -0.0186779, -0.0193421, -0.0197050,
    -0.0196972, -0.0194994, -0.0191530, -0.0186313, -0.0184911, -0.0185473, -0.0185234, -0.0179954,
    -0.0172665, -0.0167573, -0.0166474, -0.0167838, -0.0171975, -0.0175385, -0.0177894, -0.0178208,
    -0.0180657, -0.0179956, -0.0179744, -0.0179217, -0.0177646, -0.0175098, -0.0174460, -0.0175836,
    -0.0176885, -0.0176318, -0.0176357, -0.0175515, -0.0175374, -0.0175626, -0.0174738, -0.0173912,
    -0.0170891, -0.0165967, -0.0161799, -0.0158031, -0.0156977, -0.0159785, -0.0165420, -0.0172218};
}  // namespace

#if 0
TEST_F(ModelTest, InferenceLstmL) {
  if (device_count_ == 0) GTEST_SKIP();

  auto const test_resources_path = std::filesystem::path(TEST_RESOURCES_DIR);
  ModelDef model_def{(test_resources_path / "lstm_l").c_str()};

  auto constexpr batch_size = 1;
  ModelConfig config{};
  config.algorithm = ModelConfig::Algo::Standard;
  Model model{*cuda_env_, model_def, batch_size, config};
  auto const data = util::Tensor32::Load(test_resources_path / "lstm_l.npy");

  auto const num_features = model_def.NumFeatures();
  ASSERT_EQ(data.Shape().at(1), num_features);

  auto const num_steps = model_def.NumSteps();
  auto const init_size = (num_steps - 1) * batch_size * num_features;

  auto constexpr &expected = kExpectedC;
  ASSERT_TRUE(expected.size() <= data.Shape().at(0) - num_steps + 1);
  util::Tensor32 initial{util::Vector32(init_size, NAN), util::ShapeVector{num_steps - 1, num_features}};
  auto const *data_ptr = data.Data().data();
  auto const *data_start = data_ptr + init_size;
  std::copy(data_ptr, data_start, initial.Data().data());
  model.InitX(initial);

  auto input = cex::MallocHost<float>(num_features * batch_size);
  auto output = cex::MallocHost<float>(batch_size);

  for (std::size_t offset = 0; offset < expected.size(); ++offset) {
    cex::Copy(input, data_start + offset * num_features, num_features, cuda_env_->Stream());
    model.Infer(input.get());
    model.InputWait();
    EXPECT_TRUE(model.InputReady());
    model.Output(output.get(), true);
    EXPECT_TRUE(model.OutputReady());
    model.OutputWait();
    EXPECT_NEAR(output[0], expected[offset], 6e-4);
  }
}

#endif
