/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// The names of the models in the tests' resources directory (TEST_RESOURCES_DIR): the names a MODEL_PARAMS_HEADER
// gives the models (LSTM_<S|M>_NAME_ALIAS), or lstm_s and lstm_m (no test reads lstm_l). For a model named <name> the
// directory holds <name>/ (the model), <name>.npy (its input data), and <name>_expected.npy and
// <name>_expected_streaming.npy (the expected outputs, test/python/lstm_reference.py).

#pragma once

#include <nvlstm_inf/ss_gemv_impl/kernel_params.h>
#include <string>

namespace nvidia::quant::lowlat_infer::test {

inline std::string ModelS() {
#ifdef LSTM_S_NAME_ALIAS
  return LSTM_S_NAME_ALIAS;
#else
  return "lstm_s";
#endif
}

inline std::string ModelM() {
#ifdef LSTM_M_NAME_ALIAS
  return LSTM_M_NAME_ALIAS;
#else
  return "lstm_m";
#endif
}

}  // namespace nvidia::quant::lowlat_infer::test
