# mznn — a PyTorch-like, multi-language neural network library

**Version 3.0.0** · MIT · *educational & lightweight*

mznn is a neural network library whose API and design philosophy feel close to
**PyTorch**, with a deliberately simple, dependency-light implementation.

> **Implemented in Mozhi** — a first-class, pure-Mozhi neural network library
> (`mz/mznn.mz`) following the documented Mozhi language specification
> (crossberry-in/mozhi-doc). All `.mz` examples under `examples/` use mznn.
>
> **Single shared engine** — the same library also ships a C++ engine with
> Python / JavaScript / Julia / Java / Mozhi bindings, so a model trained in
> one language can be loaded in another.
>
> **Optional real-PyTorch backend** — the Python API can also run on the actual
> PyTorch library (`torch.nn`, `torch.optim`, autograd) with a broad surface
> (CNN, RNN, normalization, ...). Switch with `mznn.use_torch()` /
> `mznn.use_cpp()`.

```python
from mznn import nn, optim

model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.02)

for epoch in range(2000):
    loss = criterion(model(X), y)      # forward + loss, in the engine
    optimizer.zero_grad()
    loss.backward()                    # backprop through the engine
    optimizer.step()
```

That same loop also runs from JavaScript, Julia and Mozhi.

---

## Architecture

```
mznn/
├── core/                        # SINGLE source of truth (C++)
│   ├── include/mznn/
│   │   ├── tensor.hpp           # Tensor (2D matrix + optional grad)
│   │   ├── module.hpp           # nn.Module base (forward/backward/parameters)
│   │   ├── linear.hpp           # nn.Linear
│   │   ├── activations.hpp      # sigmoid/tanh/relu/leaky_relu/elu/gelu/silu/softmax
│   │   ├── dropout.hpp          # inverted dropout (train/eval)
│   │   ├── sequential.hpp       # nn.Sequential
│   │   ├── loss.hpp             # MSE / CrossEntropy / BCE (+ gradient)
│   │   ├── optim.hpp            # SGD / SGD+Momentum / Adam / AdamW
│   │   ├── serialize.hpp        # versioned JSON model format
│   │   ├── model.hpp            # C-facing Model wrapper + flat params
│   │   └── c_api.h              # stable C API (the binding boundary)
│   ├── src/c_api.cpp            # C API implementation
│   ├── tools/mznn_cli.cpp       # CLI + --serve JSON bridge
│   └── CMakeLists.txt / Makefile
│
├── python/mznn/                 # PyTorch-like Python frontend
│   ├── _cpp/                    #   C++ engine backend (ctypes → C API)
│   ├── _torch/                  #   real-PyTorch backend (torch.nn/optim/autograd)
│   ├── backend.py               #   use_torch() / use_cpp() switcher
│   ├── nn.py, optim.py, loss.py, functional.py   # backend-dispatching API
│   └── examples/  tests/
│
├── javascript/mznn.js           # PyTorch-like JS binding (koffi FFI → C API)
├── julia/mznn.jl                # PyTorch-like Julia binding (ccall → C API)
├── java/                        # PyTorch-like Java binding (ProcessBuilder → --serve)
├── mz/  pkg/                    # Mozhi binding (CLI / --serve bridge)
│
├── examples/                    # .mz examples that use mznn (xor, multiclass, ...)
├── tests/                       # core, python, cross-language tests
└── docs/                        # architecture, tutorial, mozhi docs
```

### Design rules

1. **One engine only** — all math lives in `core/`. Bindings only marshal data.
2. **PyTorch-like Python API** — `nn.Linear`, `nn.Sequential`, `model(x)`,
   `criterion(output, target)`, `optimizer.step()`, `model.train()/eval()`.
3. **Consistent experience across languages** — the same model can be created,
   trained, saved and loaded from any language via a shared versioned JSON format.
4. **Lightweight & educational** — CPU only, no CUDA, no heavy deps, readable code.

---

## Languages

| Language   | File                  | Notes                              |
|------------|-----------------------|------------------------------------|
| **Mozhi**  | `mz/mznn.mz`          | **pure-Mozhi implementation** (reference); all examples are `.mz` |
| **Python** | `python/mznn/`        | C++ engine (`ctypes`) or real-PyTorch backend |
| **C++**    | `core/tools/mznn_cli` | native engine CLI                  |
| **JavaScript** | `javascript/mznn.js` | `koffi` FFI → C++ engine          |
| **Java**   | `java/src/mznn/*.java`| ProcessBuilder → `--serve` bridge  |
| **Julia**  | `julia/mznn.jl`       | `ccall` → C++ engine               |

## Building & running

```bash
# 1. build the single engine
cd core && make            # -> core/build/libmznn.so  and  core/build/mznn (CLI)

# 2. Python frontend (C++ engine, default)
cd python && pip install -e .          # or: PYTHONPATH=python
python examples/xor.py

# 2b. Python on the real-PyTorch backend (optional)
pip install torch                        # CPU wheel is fine
python -c "import mznn; mznn.use_torch()"   # then run the same examples
python examples/cnn_mnistlike.py

# 3. JavaScript frontend (needs koffi)
cd javascript && npm install
node examples/xor.js

# 4. Java frontend (needs java/javac 11+; drives the C++ engine via --serve)
cd java && make run                      # compiles & runs the XOR example

# 5. Julia frontend
julia julia/examples/xor.jl

# 6. Mozhi (pure-Mozhi implementation) — .mz examples that use mznn
mozhi examples/xor.mz              # train XOR
mozhi examples/multiclass.mz       # 3-class classification
mozhi examples/regression.mz       # fit sin(x)
mozhi examples/xor_forward_demo.mz # runs on the current minimal interpreter
```

### CLI

```bash
./core/build/mznn --version
./core/build/mznn --info
./core/build/mznn --demo              # train XOR, report accuracy
./core/build/mznn --train data.csv 2000 8 tanh adam
./core/build/mznn --predict model.json 0 1
./core/build/mznn --serve             # line-JSON protocol (for bindings)
```

### Tests

```bash
make -C core test                     # C++ core tests
PYTHONPATH=python python tests/test_python.py         # Python (C++ backend)
PYTHONPATH=python python tests/test_torch_backend.py  # Python (torch backend)
(cd java && make run)                 # Java binding
NODE_PATH=$(npm root) node javascript/examples/xor.js
bash tests/cross_language.sh          # train in Python, predict in JS + C++
```

## What's supported

### C++ engine (all languages)
- **Modules**: `Linear`, activations (`ReLU`, `GELU`, `SiLU/Swish`, `Tanh`,
  `Sigmoid`, `LeakyReLU`, `ELU`, `Softmax`), `Dropout`, `Sequential`.
- **Losses**: `MSELoss`, `CrossEntropyLoss`, `BCELoss`.
- **Optimizers**: `SGD`, `SGD+Momentum`, `Adam`, `AdamW`.
- **Regularization**: L2/weight-decay, inverted dropout with `train()`/`eval()`.
- **Mini-batch training**, gradient checking, parameter access & update.
- **Versioned, portable model format** (JSON) shared by all languages.

### Real-PyTorch backend (Python only)
- The same PyTorch-like API, but executed by actual `torch` (autograd).
- Broad surface: `Conv1d/2d/3d`, `ConvTranspose2d`, `MaxPool/AvgPool`,
  `BatchNorm1d/2d`, `LayerNorm`, `GroupNorm`, `InstanceNorm`, `Flatten`,
  `Embedding`, `RNN`, `LSTM`, `GRU`, `PReLU`, `ReLU6`, `Softplus`, `Hardsigmoid`,
  and more — CPU only (CUDA optional via torch).

## License

MIT
