# Changelog

## 2.2.0 — Real-PyTorch backend + Java binding

- **Real-PyTorch backend** for the Python frontend: the same PyTorch-like API
  (`nn.Sequential`, `nn.Linear`, `optim.Adam`, `loss.backward()`) executed by
  the actual `torch` library (`torch.nn`, `torch.optim`, autograd).
  - Backend switcher: `mznn.use_torch()` / `mznn.use_cpp()` / `available_backends()`.
  - Broad `torch.nn` surface for the "all features" scope: `Conv1d/2d/3d`,
    `MaxPool/AvgPool`, `BatchNorm1d/2d`, `LayerNorm`, `GroupNorm`, `InstanceNorm`,
    `Flatten`, `Embedding`, `RNN`, `LSTM`, `GRU`, `PReLU`, `ReLU6`, `Softplus`,
    `Hardsigmoid`, and more.
  - `CrossEntropyLoss` kept compatible (softmax probabilities + class indices)
    so existing examples run unchanged.
- **Java binding** (`java/`) — PyTorch-like binding driving the C++ engine over
  the `--serve` protocol via `ProcessBuilder` (no native lib needed).
  - `MznnModel`, `MznnOptimizer` (SGD/Adam/AdamW), `MznnLoss`, `Mznn.init()`.
- Backend-dispatch architecture: C++-engine code moved into `_cpp/`, torch into
  `_torch/`; `nn`, `optim`, `loss`, `F` dispatch on the active backend.
- Examples: `backend_switch.py` (same model on both backends), `cnn_mnistlike.py`
  (CNN on torch). Docs: `docs/torch_backend.md`.

## 2.1.0 — PyTorch-like multi-language library (single engine)

Rebuilt from the ground up as a **single-engine** library:

### Core (C++)
- New `Tensor` (2D matrix + optional gradient) and `Module` foundation
  (`forward` / `backward` / `parameters` / `train` / `eval`), mirroring
  `nn.Module`. Parameters are shared (`shared_ptr<Tensor>`) so modules,
  optimizers and serialization observe the same tensors.
- Layer modules: `Linear`, activations (`sigmoid`, `tanh`, `relu`, `leaky_relu`,
  `elu`, `gelu`, `silu/swish`, `softmax`), inverted `Dropout`, `Sequential`.
- Losses: `MSE`, `CrossEntropy` (stable softmax), `BCE` — each returns value
  **and** gradient w.r.t. the output (powering `loss.backward()`).
- Optimizers as a separate concept: `SGD`, `SGD+Momentum`, `Adam`, `AdamW`.
- Manual, readable backprop with **numerical gradient verification**.
- Versioned, portable **JSON model format** (`serialize.hpp`).
- Stable **C API** (`c_api.h`) — the single boundary all bindings use.
- CLI with `--version/--info/--demo/--train/--predict` and a `--serve`
  line-JSON bridge for FFI-less languages.

### Bindings (all thin, all call the one engine)
- **Python** — primary PyTorch-like frontend via `ctypes`
  (`nn.Sequential`, `nn.Linear`, `optim.Adam`, `loss.backward()`, save/load).
- **JavaScript** — PyTorch-like binding via `koffi` FFI.
- **Julia** — PyTorch-like binding via `ccall`.
- **Mozhi** — binding via CLI / `--serve`.

### Cross-language
- The same model can be trained in one language and loaded/predicted in another
  (`tests/cross_language.sh`).

### Examples, tests, docs
- PyTorch-style examples: XOR, multi-class classification, regression.
- Core C++ self-tests, Python test suite, cross-language test.
- `docs/architecture.md` and `docs/tutorial.md`.

## 2.0.0 — Multi-language neural network library (legacy)
- 8 activations, 4 optimizers, weight init, L2/dropout, mini-batch, gradient
  check, versioned JSON model format, CLI, auto-downloading Mozhi wrapper.
- Implemented independently in each language (superseded by the single-engine
  design in 2.1.0).
