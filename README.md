# mznn — a PyTorch-like, multi-language neural network library

**Version 2.1.0** · MIT · *educational & lightweight*

mznn is a neural network library whose API and design philosophy feel close to
**PyTorch**, but with a deliberately simple, dependency-light implementation
and a **single shared engine**.

> **There is only one real neural network engine** — written in modern C++.
> Python, JavaScript, Julia and Mozhi are *thin bindings* that call into that
> one core. No network logic is ever re-implemented in another language.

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
├── python/mznn/                 # PyTorch-like Python frontend (ctypes → C API)
│   ├── nn.py, optim.py, loss.py, functional.py, module.py, tensor.py
│   └── examples/  tests/
│
├── javascript/mznn.js           # PyTorch-like JS binding (koffi FFI → C API)
├── julia/mznn.jl                # PyTorch-like Julia binding (ccall → C API)
├── mz/  pkg/                    # Mozhi binding (CLI / --serve bridge)
│
├── examples/                    # shared data + Mozhi demos
├── tests/                       # core, python, cross-language tests
└── docs/                        # architecture & tutorials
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

| Language   | File                  | How it reaches the engine          |
|------------|-----------------------|------------------------------------|
| **Python** | `python/mznn/`        | `ctypes` → C API (primary frontend)|
| **C++**    | `core/tools/mznn_cli` | native (it *is* the engine)        |
| **JavaScript** | `javascript/mznn.js` | `koffi` FFI → C API               |
| **Julia**  | `julia/mznn.jl`       | `ccall` → C API                    |
| **Mozhi**  | `mz/mznn.mz`          | CLI / `--serve` JSON bridge        |

## Building & running

```bash
# 1. build the single engine
cd core && make            # -> core/build/libmznn.so  and  core/build/mznn (CLI)

# 2. Python frontend
cd python && pip install -e .          # or: PYTHONPATH=python
python examples/xor.py

# 3. JavaScript frontend (needs koffi)
cd javascript && npm install
node examples/xor.js

# 4. Julia frontend
julia julia/examples/xor.jl

# 5. Mozhi frontend
mozhi examples/xor_demo.mz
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
PYTHONPATH=python python tests/test_python.py      # Python tests
NODE_PATH=$(npm root) node javascript/examples/xor.js
bash tests/cross_language.sh          # train in Python, predict in JS + C++
```

## What's supported

- **Modules**: `Linear`, activations (`ReLU`, `GELU`, `SiLU/Swish`, `Tanh`,
  `Sigmoid`, `LeakyReLU`, `ELU`, `Softmax`), `Dropout`, `Sequential`.
- **Losses**: `MSELoss`, `CrossEntropyLoss`, `BCELoss`.
- **Optimizers**: `SGD`, `SGD+Momentum`, `Adam`, `AdamW`.
- **Regularization**: L2/weight-decay, inverted dropout with `train()`/`eval()`.
- **Mini-batch training**, gradient checking, parameter access & update.
- **Versioned, portable model format** (JSON) shared by all languages.

## License

MIT
