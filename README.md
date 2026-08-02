# mznn — Mozhi Neural Network

A lightweight neural network library for the Mozhi programming language. Uses Python (numpy) and C++ implementations, controlled from Mozhi (.mz) via `run_py()` and `run_cpp()`.

## Features

- **Feedforward MLP** — Multi-layer perceptron with configurable architecture
- **Backpropagation** — Gradient descent with mini-batch training
- **Activation functions** — sigmoid, tanh, relu, softmax
- **Loss functions** — MSE, cross-entropy
- **Save/Load** — Model serialization as JSON
- **Dual implementation** — Python (numpy) and C++ (no dependencies)
- **Mozhi integration** — Control everything from .mz files

## Quick Start

### From Mozhi (.mz)

```mozhi
import mod from "mz/mznn.mz"

# Run XOR demo
mod.demo()

# Train a model
mod.train("data.csv", "2 4 1", 1000, "model.json")

# Predict
mod.predict("model.json", "0.5,0.3")
```

### Full Pipeline

```mozhi
import mod from "mz/mznn.mz"

# Run complete XOR pipeline: create data → train → predict
mod.run_xor_pipeline()
```

### From Python directly

```python
from mznn import NeuralNetwork
import numpy as np

# XOR problem
X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([[0], [1], [1], [0]])

# Create and train
nn = NeuralNetwork([2, 4, 1], activation='tanh', learning_rate=0.5)
nn.train(X, y, epochs=2000)

# Predict
print(nn.predict(X))
print(f"Accuracy: {nn.accuracy(X, y)}")

# Save
nn.save('model.json')
```

### From C++ directly

```bash
g++ -O2 -o mznn cpp/mznn.cpp
./mznn --demo
```

## Architecture

```
mznn/
├── python/
│   ├── mznn.py          # Python implementation (numpy)
│   └── __init__.py      # Package init
├── cpp/
│   └── mznn.cpp         # C++ implementation (no deps)
├── mz/
│   └── mznn.mz          # Mozhi wrapper (calls Python/C++)
├── pkg/
│   └── mznn/
│       ├── package.toml  # Package metadata
│       ├── src/mod.mz    # Same as mz/mznn.mz
│       ├── README.md
│       ├── examples/
│       └── tests/
├── examples/
│   ├── xor_demo.mz      # XOR demo from Mozhi
│   ├── train_demo.mz    # Training demo
│   └── data.csv         # Sample data
├── tests/
│   └── test_basic.mz    # Basic tests
└── README.md            # This file
```

## API

### Mozhi (`mz/mznn.mz`)

| Function | Description |
|----------|-------------|
| `demo()` | Run XOR demo using Python |
| `demo_cpp()` | Run XOR demo using C++ |
| `train(data, layers, epochs, output)` | Train on CSV data |
| `train_custom(data, layers, act, loss, lr, epochs, output)` | Train with custom params |
| `predict(model, input)` | Predict using saved model |
| `predict_csv(model, csv)` | Predict from CSV file |
| `create_xor_data()` | Create XOR dataset CSV |
| `info()` | Show library info |
| `run_xor_pipeline()` | Full pipeline: data → train → predict |

### Python (`python/mznn.py`)

| Class/Function | Description |
|----------------|-------------|
| `NeuralNetwork(layers, activation, loss, lr)` | Create network |
| `nn.train(X, y, epochs, batch_size)` | Train |
| `nn.predict(X)` | Predict |
| `nn.predict_class(X)` | Binary classification |
| `nn.accuracy(X, y)` | Compute accuracy |
| `nn.save(filepath)` | Save to JSON |
| `NeuralNetwork.load(filepath)` | Load from JSON |
| `Activation` | sigmoid, tanh, relu, softmax |
| `Loss` | MSE, cross-entropy |

### CLI

```bash
# Python
python3 python/mznn.py --demo
python3 python/mznn.py --train data.csv --layers 2 4 1 --epochs 1000 --output model.json
python3 python/mznn.py --predict "0.5,0.3" --model model.json

# C++
g++ -O2 -o mznn cpp/mznn.cpp
./mznn --demo
```

## Examples

### XOR Problem

```mozhi
import mod from "mz/mznn.mz"
mod.run_xor_pipeline()
```

Output:
```
=== mznn: Full XOR Pipeline ===
--- Step 1: Create XOR data ---
XOR data created at /tmp/mznn_xor.csv
--- Step 2: Train model ---
Training neural network...
Epoch 0/1000 — loss: 0.250000 — acc: 0.5000
...
Epoch 999/1000 — loss: 0.001234 — acc: 1.0000
--- Step 3: Predict ---
Predictions:
  Input 0: [0.0123] (expected 0)
  Input 1: [0.9876] (expected 1)
  Input 2: [0.9891] (expected 1)
  Input 3: [0.0105] (expected 0)
=== Pipeline complete! ===
```

## Requirements

- **Mozhi v2.4.0+** (for `run_py()`, `run_cpp()`, `write_file()`)
- **Python 3** with `numpy` (for Python implementation)
- **g++** (for C++ implementation)

## License

MIT
