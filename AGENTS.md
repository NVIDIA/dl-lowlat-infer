# AGENTS.md

Canonical agent instructions for this repository.

## Project

Low-latency single-step streaming LSTM (and related) inference on NVIDIA GPUs: CUDA, cuBLAS/cuBLASLt, and custom persistent-timing kernels. Batch size is always 1 (one timestep per inference call).

Model sizes (features / steps / layers / units): `lstm_s` 128/64/2/96, `lstm_m` 192/96/3/160, `lstm_l` 512/128/4/736.

## Build, test, Docker

```bash
cmake -DCMAKE_BUILD_TYPE=Release -DCPU_ARCH=native -DCMAKE_CUDA_ARCHITECTURES="120a-real" -B build
cmake --build build --parallel
cd build/ && ctest
```

Key CMake options: `CMAKE_BUILD_TYPE`, `CPU_ARCH` (default `icelake-server` on x86, `native` elsewhere; use `native` locally), `CMAKE_CUDA_ARCHITECTURES` (e.g. `90a-real`, `100a-real`, `120a-real`), `CMAKE_INSTALL_PREFIX`, `BUILD_TESTS`, `USE_NVTX`, `USE_GDRCOPY`, `USE_PCIE_OUTBOUND_ATOMICS`. Some timing tests fail in Debug.

Docker (needs NVIDIA Container Toolkit; `LOCAL_USER=1` for mounted-volume permissions):

```bash
make -C docker CUDA_ARCHS=120a-real LOCAL_USER=1 develop_run
make -C docker CUDA_ARCHS=120a-real release_run
make -C docker CUDA_ARCHS=120a-real LOCAL_USER=1 models_run
make -C docker CUDA_ARCHS=120a-real test_run
```

Requires Git LFS to clone (`sudo apt-get install git-lfs` on Ubuntu). Runtime stack: CUDA 13.0+, cuBLAS, OpenMP 4.5+; optional cuBLASLt and GDRCopy. Tests use Google Test (CUTLASS only in `cutlass_test.cu`). No cuDNN.

## Formatting

- Install hooks once per clone: `pip install pre-commit && pre-commit install`
- Run all checks manually: `pre-commit run --all-files`
- C/C++/CUDA: `clang-format -i <files>` with the repo `.clang-format`
- CMake: `cmake-format -i <files>`
- Python: `ruff check --fix src/python test/python scripts && ruff format src/python test/python scripts`
- Host C++ static analysis: configure `build/`, then run `python3 scripts/run_clang_tidy.py --build-dir build`

See [CODING_GUIDELINES.md](CODING_GUIDELINES.md) for the complete tooling and
changed-line clang-tidy workflow.

## Commit messages

Use Conventional Commits in the form
`<type>(optional-scope): <imperative summary>`. Allowed types are `feat`, `fix`,
`perf`, `refactor`, `docs`, `test`, `build`, `ci`, `chore`, and `revert`.
Keep the summary lowercase and do not end it with a period.

## Hard constraints

- Batch size must be 1; streaming one timestep per call
- `--algo=SingleStepGemv` requires `--precision=16` (FP16)
- LSTM gate order in `.npy` storage is **iofc** (not Wikipedia fioc / PyTorch ifco); reorder when converting formats
- Commits must be signed off: `git commit -s` (DCO 1.1)

## Architecture

Layered flow: **Benchmark** → **ModelInstance** (DataIterator + InferenceResult) → **ModelInterface** implementations.

Notable models: `ModelSingleStep` (cuBLAS), `ModelAsSingleStepGemv` (kernels launched once and kept spinning) / `ModelSingleStepGemv` (kernels launched per inference), both with the kernels in `ss_gemv_impl/`, `PingPongModelPersistent` (baseline). FP16 by default uses the register-resident kernels of `ss_gemv_impl/fp16_reg/`: S on 1 CTA and M on 8 CTAs in one cluster stay resident; L on 92 CTAs is launched per inference (L is never resident). The block, cluster and device-wide kernels of `ss_gemv_impl/` (S: one block; M: TBC; L: device-wide, FP16 only) run FP32 S and M, builds without `USE_FP16_REG_KERNELS`, and configurations the register kernels do not take (too many instances, or CTAs that do not fit). CPU–GPU sync via atomics/spin.

CLI `--algo`: `SingleStep`, `SingleStepStreaming`, `SingleStepGemv`, or PingPong via `--ping-pong`. Config lives in `ModelConfig.cuh` (`data_type`, `algorithm`, `pre_compute`, `use_cublas_lt`, `as_supported`, `use_gdrcopy`).

## Key paths

Under `src/cpp/nvlstm_inf/` (and related): `main.cu`, `Benchmark.*`, `ModelInstance.*`, `ModelInterface.h`, `ModelConfig.cuh`, `ModelDef.*`, `CudaEnv.*`, `ss_gemv_impl/`, `gdrcopy_util.*`. Python helpers in `src/python/`.

## Where to look next

Long playbooks are **not** repeated here. See [README.md](README.md) for generate/run/validate recipes, multi-instance (`--cpuset` / `--num-instances`), performance tuning (CPU governor, GPU clocks, NUMA), Docker details, and GDRCopy.
