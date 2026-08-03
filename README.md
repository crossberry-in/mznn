# mznn — Mozhi Neural Network v2.0.0

A lightweight, educational neural network library for Mozhi. Multi-language: Python, C++, JavaScript, Julia.

## What's New in v2.0.0

- **8 activation functions**: sigmoid, tanh, relu, leaky_relu, elu, gelu, swish, softmax
- **4 optimizers**: SGD, Momentum, Adam, AdamW (with decoupled weight decay)
- **Weight initialization**: Xavier/Glorot, He/Kaiming, orthogonal, normal, auto (selects based on activation)
- **Regularization**: L2 weight decay, dropout (inverted, with train/eval mode)
- **Mini-batch training** with shuffling
- **Loss functions**: MSE, cross-entropy, categorical cross-entropy
- **Gradient checking**: numerical gradient verification
- **Versioned JSON model format** (cross-language compatible)
- **Better CLI**: --demo, --train, --predict, --info, --version, --emit-python, --emit-js
- **Auto-download**: .mz wrapper downloads binary from GitHub release

## Quick Start

### From Mozhi (auto-download binary)

```mozhi
import mod from "mznn"
mod.demo()  # downloads binary, runs XOR at 100% accuracy
```

### From Python

```python
from mznn import NeuralNetwork
import numpy as np

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])

nn = NeuralNetwork([2,8,1], activation='tanh', optimizer='adam', lr=0.01, seed=42)
nn.train(X, y, epochs=2000, batch_size=4)
print(f"Accuracy: {nn.accuracy(X, y)}")  # 1.0

# Gradient check
err = nn.gradient_check(X, y)
print(f"Gradient error: {err:.2e}")  # < 1e-4

# Save/Load
nn.save('model.json')
nn2 = NeuralNetwork.load('model.json')
```

### From C++ (binary)

```bash
g++ -std=c++17 -O2 -s -o mznn cpp/mznn.cpp -lm
./mznn --demo
./mznn --train data.csv 2000
./mznn --info
```

### From JavaScript

```bash
node javascript/mznn.js --demo
```

## Design Philosophy

mznn stays simple and multi-language on purpose:
- **Educational first** — code should be readable by a motivated student
- **No heavy dependencies** — numpy for Python is fine; no Eigen/Torch/etc
- **CPU only** — no GPU, CUDA, or native acceleration
- **MLP only** — no CNN, RNN, attention, or transformers
- **Consistent API** — same concepts across Python, C++, JS, Julia
- **Cross-language models** — train in Python, predict in C++

## Languages

| Language | File | Features |
|----------|------|----------|
| Python | `python/mznn.py` | Full: 8 activations, 4 optimizers, save/load, gradient check |
| C++ | `cpp/mznn.cpp` | Full: 7 activations, 4 optimizers, mini-batch, CLI |
| JavaScript | `javascript/mznn.js` | Full: 7 activations, Adam, mini-batch |
| Julia | `julia/mznn.jl` | Basic: sigmoid, tanh, relu, SGD |

## License

MIT
