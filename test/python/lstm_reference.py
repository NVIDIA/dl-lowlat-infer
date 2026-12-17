# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expected outputs of an LSTM model directory for the C++ tests, computed in float64 with numpy.

The model directory has the layout the tests and nvLstmInf read (input_size.npy, lstm_<l>_W/_R/_B.npy in ONNX layout
and iofc gate order, mul.npy, add.npy). For a data file of rows x_0, x_1, ... it writes

  <prefix>_expected.npy            full window: output j is the model over rows j .. j + num_steps - 1 from a zero state
  <prefix>_expected_streaming.npy  streaming: output j is the output at row j of one run over the rows from row 0
                                   and a zero state, the state carried from row to row

as float64 vectors, the files test/cpp/nvlstm_inf/model_test.cu compares against.
"""

import argparse
import pathlib

import numpy as np


def load_model(model_dir: pathlib.Path):
    num_steps, num_features = (int(v) for v in np.load(model_dir / "input_size.npy"))
    layers = []
    while (model_dir / f"lstm_{len(layers)}_W.npy").is_file():
        layer = len(layers)
        w = np.load(model_dir / f"lstm_{layer}_W.npy").astype(np.float64)[0]  # (4U, K), gates i, o, f, c
        r = np.load(model_dir / f"lstm_{layer}_R.npy").astype(np.float64)[0]  # (4U, U)
        b = np.load(model_dir / f"lstm_{layer}_B.npy").astype(np.float64)[0]  # (8U,): W bias, then R bias
        units = r.shape[1]
        layers.append((w, r, b[: 4 * units] + b[4 * units :]))
    mul = np.load(model_dir / "mul.npy").astype(np.float64).reshape(-1)
    add = float(np.load(model_dir / "add.npy").astype(np.float64).reshape(-1)[0])
    return num_steps, num_features, layers, mul, add


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def step(layers, x, state):
    """One time step through all layers; state is a list of (h, c) per layer, updated in place."""
    for layer, (w, r, b) in enumerate(layers):
        h, c = state[layer]
        z = w @ x + r @ h + b
        i, o, f, g = np.split(z, 4)
        c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
        h = sigmoid(o) * np.tanh(c)
        state[layer] = (h, c)
        x = h
    return x


def zero_state(layers):
    return [(np.zeros(r.shape[1]), np.zeros(r.shape[1])) for _, r, _ in layers]


def full_window(model, data, count):
    num_steps, _, layers, mul, add = model
    out = np.empty(count)
    for j in range(count):
        state = zero_state(layers)
        for row in data[j : j + num_steps]:
            h = step(layers, row, state)
        out[j] = h @ mul + add
    return out


def streaming(model, data, count):
    _, _, layers, mul, add = model
    state = zero_state(layers)
    out = np.empty(count)
    for t, row in enumerate(data[:count]):
        out[t] = step(layers, row, state) @ mul + add
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=pathlib.Path, required=True)
    parser.add_argument("--data", type=pathlib.Path, required=True, help="input rows, .npy of shape (rows, features)")
    parser.add_argument("--prefix", type=pathlib.Path, required=True, help="output path prefix, e.g. dir/lstm_s")
    parser.add_argument("--count", type=int, default=128, help="outputs per file")
    args = parser.parse_args()

    model = load_model(args.model_dir)
    num_steps, num_features = model[0], model[1]
    data = np.load(args.data).astype(np.float64)
    assert data.ndim == 2 and data.shape[1] == num_features, f"data {data.shape}, model features {num_features}"
    assert data.shape[0] >= args.count + num_steps - 1, "not enough rows"
    for suffix, fn in (("_expected.npy", full_window), ("_expected_streaming.npy", streaming)):
        path = pathlib.Path(str(args.prefix) + suffix)
        np.save(path, fn(model, data, args.count), allow_pickle=False)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
