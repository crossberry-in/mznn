# mznn — Mozhi Neural Network

A multi-language neural network library for Mozhi. Python + C++ + Julia + JavaScript implementations, controlled from Mozhi (.mz) via `run_py()`, `run_cpp()`, and `run()`.

**No local files needed** — the .mz wrapper auto-downloads from the GitHub release.

## Quick Start

### From Mozhi (auto-download)

```mozhi
import mod from "mznn"

# Auto-downloads implementations from GitHub on first use
mod.demo()        # Python XOR demo
mod.demo_cpp()    # C++ XOR demo (compiles on the fly)
mod.demo_js()     # JavaScript XOR demo
mod.demo_all()    # Run all available language demos

# Train on CSV data
mod.train("data.csv", "2 4 1", 1000, "model.json")

# Predict
mod.predict("model.json", "0.5,0.3")
```

### Install via pkg

```bash
pkg install mznn
```

## 4 Language Implementations

| Language | File | Features | Dependencies |
|----------|------|----------|--------------|
| **Python** | `python/mznn.py` | Full MLP, mini-batch, save/load, softmax | numpy |
| **C++** | `cpp/mznn.cpp` | MLP, backprop, Xavier init | none (g++ to compile) |
| **JavaScript** | `javascript/mznn.js` | ES6 class, Box-Muller init | Node.js |
| **Julia** | `julia/mznn.jl` | Full MLP with modules | Julia |

## Features

- **Feedforward MLP** — Configurable architecture (any number of layers)
- **Backpropagation** — Gradient descent with mini-batch training
- **Activation functions** — sigmoid, tanh, relu, softmax
- **Loss functions** — MSE, cross-entropy
- **Save/Load** — Model serialization as JSON
- **Auto-download** — .mz wrapper downloads from GitHub release
- **XOR demo** — Classic XOR problem, 100% accuracy in all languages

## How Auto-Download Works

When you `import mod from "mznn"` and call `demo()`, the wrapper:

1. Checks if `python/mznn.py` exists locally
2. If not, checks `.mozhi/libs/mznn/`
3. If still not found, downloads from `https://github.com/crossberry-in/mznn/releases/download/v1.0.0/mznn.py`
4. Caches the file in `.mozhi/libs/mznn/` for future use
5. Runs the implementation

This means you can use mznn **without cloning the repo** — just import it.

## Usage Examples

### XOR Demo (all languages)

```mozhi
import mod from "mznn"
mod.demo_all()
```

### Train a Custom Model

```mozhi
import mod from "mznn"

# Create training data
write_file("data.csv", "0,0,0\n0,1,1\n1,0,1\n1,1,0")

# Train
mod.train("data.csv", "2 4 1", 2000, "model.json")

# Predict
mod.predict("model.json", "0,1")  # Should output ~1.0
```

### From Python Directly

```python
from mznn import NeuralNetwork
import numpy as np

X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([[0], [1], [1], [0]])

nn = NeuralNetwork([2, 4, 1], activation='tanh', learning_rate=0.5)
nn.train(X, y, epochs=2000)
print(nn.predict(X))  # 100% accuracy
nn.save('model.json')
```

### From C++ Directly

```bash
g++ -O2 -o mznn cpp/mznn.cpp
./mznn --demo
```

### From JavaScript Directly

```bash
node javascript/mznn.js
```

## Architecture

```
mznn/
├── python/mznn.py          # Python (numpy, 250+ lines)
├── cpp/mznn.cpp            # C++ (no deps, 280+ lines)
├── javascript/mznn.js      # JavaScript (Node.js, 200+ lines)
├── julia/mznn.jl           # Julia (200+ lines)
├── mz/mznn.mz              # Mozhi wrapper (auto-download, multi-language)
├── pkg/mznn/               # PKG manager package
│   ├── package.toml
│   ├── src/mod.mz
│   └── ...
├── examples/
│   ├── xor_demo.mz
│   ├── train_demo.mz
│   └── data.csv
├── tests/test_basic.mz
├── .github/workflows/release.yml  # Auto-release on tag
└── README.md
```

## GitHub Release

All files are available as release assets:

```
https://github.com/crossberry-in/mznn/releases/download/v1.0.0/mznn.py
https://github.com/crossberry-in/mznn/releases/download/v1.0.0/mznn.cpp
https://github.com/crossberry-in/mznn/releases/download/v1.0.0/mznn.js
https://github.com/crossberry-in/mznn/releases/download/v1.0.0/mznn.jl
https://github.com/crossberry-in/mznn/releases/download/v1.0.0/mznn.mz
https://github.com/crossberry-in/mznn/releases/download/v1.0.0/package.toml
```

## In mozhi-pkg Registry

```bash
pkg install mznn
```

Or just import directly — the wrapper handles everything:

```mozhi
import mod from "mznn"
mod.demo()
```

## Requirements

- **Mozhi v2.4.0+** (for `run_py()`, `run_cpp()`, `run()`, file I/O)
- **Python 3 + numpy** (for Python implementation)
- **g++** (for C++ implementation)
- **Node.js** (for JavaScript implementation)
- **Julia** (for Julia implementation)

You only need ONE of the above — the wrapper auto-detects what's available.

## License

MIT
