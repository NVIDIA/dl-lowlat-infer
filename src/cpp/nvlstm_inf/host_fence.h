/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#ifndef NLSTMINF_SRC_CPP_NVLSTMINF_HOST_FENCE_H_
#define NLSTMINF_SRC_CPP_NVLSTMINF_HOST_FENCE_H_

namespace nvidia::quant::lowlat_infer {

// Orders the host's earlier stores to pinned host memory (e.g. the step's input) before a later store that a device
// reads over PCIe (e.g. the signal it polls), as Linux's dma_wmb(). On Arm a release store orders only for the inner
// shareable domain, which a GPU on PCIe is outside of; dmb oshst covers it. Nothing on x86, whose stores are ordered
// for devices too. Host code only.
inline void DeviceVisibleStoreFence() {
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDA_ARCH__)
  __asm__ __volatile__("dmb oshst" ::: "memory");
#endif
}

}  // namespace nvidia::quant::lowlat_infer

#endif  // NLSTMINF_SRC_CPP_NVLSTMINF_HOST_FENCE_H_
