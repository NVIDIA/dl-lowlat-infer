# Timing of persistent kernels

## Algorithm Outline

Each inference computes the last time step of the window: the LSTM layers for the newest input, from the states that the
precompute has prepared (for lstm_s and lstm_m see Resident Precompute, for lstm_l Launch-Per-Iteration Mode, below). A
persistent kernel computes that step: its weights are already in shared memory and registers when the step starts, so
the timed step only waits for the host's signal, computes, and writes the output. The output is a single float, and
writing it also tells the CPU that the step is done.

How long the kernel stays alive depends on the model:

- **lstm_s and lstm_m**: launched once at startup and kept spinning for the whole run (Always-Spinning Mode below), up
  to 32 instances of lstm_s and 16 of lstm_m (8 on compute capability 9.x to 11.x). With more instances, they are
  launched per inference.
- **lstm_l**: launched per inference, its weights loaded before the timed step starts (Launch-Per-Iteration Mode
  below).

Which kernel runs:

- **FP16 register-resident kernels** (`ss_gemv_impl/fp16_reg/`), the default for FP16: one CTA for lstm_s, 8 CTAs in
  one thread block cluster for lstm_m, 92 CTAs for lstm_l (FP16 Register-Resident Kernels below).
- **Block, cluster and device-wide kernels** (`ss_gemv_impl/`), for FP32, builds with `-DUSE_FP16_REG_KERNELS=OFF`, and
  where the FP16 register-resident kernels do not apply: one CTA for lstm_s (`gemv_lstm_bp_impl.cu`), a thread block
  cluster of 5 or 10 CTAs for lstm_m depending on the SM architecture (`gemv_lstm_tbc_impl.cu`), and nearly the entire
  device for lstm_l (`gemv_lstm_dev_impl.cu`, FP16 only).

All of them share the same memory layout and timing conventions.

## Two Timing Modes

The implementation supports two modes controlled by `DEVICE_ALWAYS_SPIN` macro in kernels and `model_config.as_supported` in main.cu:

### Always-Spinning Mode (lstm_s, lstm_m)
When `as_supported=true`:
- Kernel is launched once during initialization and spins indefinitely
- Weights remain in shared memory/registers throughout benchmark lifetime
- Each iteration: CPU signals → GPU computes → GPU signals back
- No kernel launch overhead in timing measurements

### Launch-Per-Iteration Mode (lstm_l)
When `as_supported=false`:
- Persistent kernel is launched at each iteration
- Timing starts AFTER weights are loaded into shared memory/registers
- Kernel still does multiple layers in a single computation without additional weights loading/unloading.
- Required because lstm_l needs to unload the model to perform precompute; lstm_l is never resident
- In a build with `USE_FP16_REG_L_GRAPH` (on by default on x86), FP16 `lstm_l` by default captures the kernel at the
  root of its step's precompute graph (`--lstm-l-in-graph=0`: off), so that a step is one graph launch, and
  `--steps-per-graph=N` puts N steps in one graph (by default 8)
  (`ss_gemv_impl/fp16_reg/README.md`). The timed step is the same; the host's work per step and the gap between the
  kernel and the precompute (and so the throughput) are not.

### FP16 Register-Resident Kernels
By default (CMake `USE_FP16_REG_KERNELS`; `-DUSE_FP16_REG_KERNELS=OFF` keeps the block, cluster and device-wide
kernels), FP16 runs use the kernels of `ss_gemv_impl/fp16_reg/` (README.md there) instead: lstm_s on one CTA in
always-spinning mode (launched per iteration, it keeps the block kernel, `gemv_lstm_bp_impl.cu`), lstm_m on 8 CTAs in
one cluster in always-spinning mode, lstm_l on several CTAs launched per iteration, every weight on chip and FP16 math.
They follow the same timing conventions and host signals as the block, cluster and device-wide kernels. lstm_m and
lstm_l use them only if all of their CTAs fit the device at once; otherwise they run the cluster and device-wide kernels
(`gemv_lstm_tbc_impl.cu`, `gemv_lstm_dev_impl.cu`). lstm_m launched per iteration (more than 16 of lstm_m, 8 on compute
capability 9.x to 11.x) also keeps the cluster kernel. FP32 runs keep the block and cluster kernels (lstm_s and lstm_m;
the device-wide lstm_l kernel is FP16 only).

### Resident Precompute
In always-spinning mode the next step's states come from the precompute (`ModelSingleStep`, a cuBLAS graph per step) and
reach the kernel with two host signals per step: the first releases the states, which the kernel loads and acknowledges
outside the timed step; the second starts the step. Built with `USE_SINGLE_STEP_RESIDENT` (on by default on x86), FP16
lstm_s / lstm_m by default instead run the precompute as a second resident kernel per instance (`--precompute-resident=0`:
off; where it does not fit, the cuBLAS precompute)
(`single_step/README.md`): it publishes each step's states into one of two slots with a ready word, the FP16 register
kernel loads them as soon as the ready word says so, and the host gives one signal per step, the step's start. The timed
step is the same; the host's work per step (and so the throughput) is not. INIT is acknowledged by every CTA, and the
host waits for it before the next step.

## High-Level Timing Workflow

The persistent timing mechanism uses CPU/GPU atomic synchronization primitives to achieve ultra-low latency:

1. **Initialization** (in the `PreProcess` method of ModelAsSingleStepGemv.cu, launched once, or of
   ModelSingleStepGemv.cu, launched per step or inside the precompute graph):
   - Kernel is launched (once for always-spinning, per-iteration otherwise)
   - GPU signals CPU it's ready (after weights loaded)
   - CPU spins waiting for ready signal

2. **Per-Inference** (in `LstmForward` method from ModelPersistentBase.cuh):
   - CPU starts timer
   - CPU signals GPU to load input and compute
   - No kernel launch in always-spinning mode

3. **Completion** (in `Output` method from ModelPersistentBase.cuh):
   - GPU performs LSTM forward pass
   - GPU signals completion by writing output value
   - CPU stops timer when value received

**Important note**: We start timing before signaling the GPU and stop after obtaining output, measuring true end-to-end latency including synchronization overhead.

## Synchronization Mechanism: Switch Protocol vs Atomic Exchange

The synchronization has two variants. The build selects one with `DISABLE_ATOMIC_EXCHANGE` (kernel_params.h and
util.h); the system it runs on does not.

### Switch Protocol (`DISABLE_ATOMIC_EXCHANGE=1`, the default)

The default on every platform: it works over PCIe and over a coherent link (such as Grace Hopper's C2C) alike.
- A `device_spin_switch` variable alternates between 0 and 1
- Signal value alternates each iteration to prevent race conditions
- Both CPU and GPU toggle the switch after each barrier
- Functions: `gpu_cpu_sync_part_1_no_aex()` and `poll_load()` in gemv_lstm_utils.cuh

### Atomic Exchange (`DISABLE_ATOMIC_EXCHANGE=0`)

Needs a coherent link: over PCIe, `compare_exchange_strong` on host memory is not guaranteed to work. Such a build
starts its persistent models only where the GPU accesses host memory coherently as the run sees it
(`CudaEnv::HostCoherent()`: detected, and not `--host-coherent=0`; README, "Coherent and PCIe-attached GPUs"), and
stops with an error otherwise. Built with `-DDISABLE_ATOMIC_EXCHANGE=0` in `CMAKE_CXX_FLAGS` and `CMAKE_CUDA_FLAGS`:
- CPU uses `compare_exchange_strong` to atomically read and reset signals
- GPU uses atomic exchange operations
- Functions: `gpu_cpu_sync_part_1()` and `poll_atomic()` in gemv_lstm_utils.cuh

On a coherent system that saves some latency (GH200: `lstm_m` 0.3 to 0.4 us with the cuBLAS precompute, see
`single_step/README.md`), but `USE_SINGLE_STEP_RESIDENT` and `USE_FP16_REG_L_GRAPH` need the switch protocol: a build
with either of them and `-DDISABLE_ATOMIC_EXCHANGE=0` fails to compile (a `static_assert`).

## Device Side Signaling

On the GPU side, three synchronization primitives handle CPU-GPU coordination (all in gemv_lstm_utils.cuh):

### 1. GPU Notifies CPU Ready
`gpu_cpu_sync_part_0()` signals the CPU that the kernel is initialized and weights are loaded. Thread rank 0 writes the ready signal to host memory using atomic store or exchange.

### 2. GPU Waits for CPU Start Signal
The kernel spins waiting for CPU to signal that input is ready:
- Switch protocol (default): `gpu_cpu_sync_part_1_no_aex()` uses `poll_load()` with alternating signal values and
  toggles `device_spin_switch`
- Atomic exchange: `gpu_cpu_sync_part_1()` uses `poll_atomic()` with compare-exchange

See gemv_lstm_bp_impl.cu, gemv_lstm_tbc_impl.cu, gemv_lstm_dev_impl.cu and fp16_reg/gemv_lstm_fp16_reg_impl.cu for
usage.

### 3. GPU Signals Completion
`gpu_cpu_sync_part_2()` writes the output value which also serves as completion signal. Thread rank 0 atomically writes the regressed float value to host memory.

All model sizes (lstm_s, lstm_m, lstm_l) use these same primitives with different cooperative group types (block, cluster, or grid). In the FP16 register-resident kernels on several CTAs, CTA 0 sends the output, and by default it alone waits for the host's signal and passes it on to the other CTAs (a go word in global memory, or through shared memory in the cluster), with the input. With `--gdrcopy` on a staged run where the GPU does not access host memory coherently (PCIe; `-DGDRCOPY_DEVICE_INPUT=0|1` overrides), every CTA reads the input from device memory itself, and the resident kernels' CTAs each wait for the device signal word themselves, with the default switch protocol (`DISABLE_ATOMIC_EXCHANGE=1`; `fp16_reg/gemv_lstm_fp16_reg_impl.cu`).

## Host Side Signaling

The CPU orchestrates timing using atomic spin loops:

### 1. CPU Waits for GPU Ready
In `PreProcess()` method (ModelAsSingleStepGemv.cu), CPU spins until GPU signals ready using `poll_atomic()` from gemv_lstm.h. This waits for the ready signal value, then resets it.

### 2. CPU Signals GPU to Start
In `LstmForward()` method (ModelPersistentBase.cuh), CPU signals GPU to proceed using `SignalReleaseDevice()`. This does NOT launch kernels in always-spinning mode.

With the switch protocol (the default), the signal value is multiplied by the switch value (0 or 1), and the switch is toggled after each call to ensure alternating signal values.

### 3. CPU Waits for Output
In `Output()` method (ModelPersistentBase.cuh), CPU spins using `poll_load()` until GPU writes the result value. The CPU copies the output value from pinned memory.

After output is fetched, timing is stopped in ModelInstance.cu.

## Switch Management

With the switch protocol (`DISABLE_ATOMIC_EXCHANGE=1`, the default, over PCIe and coherent links alike), the
`device_spin_switch` variable alternates between 0 and 1:

**Initialization and Management** (ModelPersistentBase.cuh):
- Switch starts at 1 (`SIGNAL_SWITCH_INIT_VALUE`)
- CPU side: `DeviceSignalSwitch()` method returns reference to switch variable
- GPU side: Local `device_spin_switch` variable passed to sync functions
- Reset: Must be reset to initial value when kernels are re-launched (in `InitX()` method)

Both CPU and GPU toggle the switch after each synchronization barrier, ensuring signal values alternate between iterations and preventing race conditions.
