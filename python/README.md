# mznn (Python frontend)

A lightweight, **PyTorch-like** neural network library with two interchangeable
backends behind one API:

| Backend | Engine | Notes |
|---------|--------|-------|
| `cpp` (default) | single C++ core (`core/build/libmznn.so`) | shared by Python / JS / Julia / Java / Mozhi; portable JSON models |
| `torch` | the **real PyTorch** library | `torch.nn`, `torch.optim`, autograd; broad surface (CNN/RNN/...) |

## Install

```bash
# C++ engine (required for the default cpp backend)
cd core && make

# Python package (from the repo)
cd python && pip install -e .      # or set PYTHONPATH=python

# optional: real-PyTorch backend
pip install torch                    # CPU wheel is fine
```

## Quick start (identical for both backends)

```python
import numpy as np
from mznn import nn, optim

X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=np.float64)
y = np.array([[0],[1],[1],[0]], dtype=np.float64)

model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.02)

model.train()
for epoch in range(2000):
    loss = criterion(model(X), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

model.eval()
print(model(X).numpy())      # -> ~[[0],[1],[1],[0]]
```

## Choosing a backend

```python
import mznn
print(mznn.available_backends())   # ['cpp', 'torch']
mznn.use_torch()                    # run on real PyTorch
mznn.use_cpp()                      # back to the C++ engine (default)
```

The exact same training code works on both. `examples/backend_switch.py` trains
the same model on each and compares predictions.

## API (mirrors PyTorch)

| Concept            | mznn |
|--------------------|------|
| Modules            | `nn.Linear`, `nn.ReLU`, `nn.Tanh`, `nn.Sigmoid`, `nn.GELU`, `nn.SiLU`, `nn.Softmax`, `nn.Dropout`, `nn.Sequential` |
| (torch backend)    | `nn.Conv2d`, `nn.MaxPool2d`, `nn.BatchNorm1d/2d`, `nn.LayerNorm`, `nn.LSTM`, `nn.GRU`, `nn.Embedding`, `nn.Flatten`, ... |
| Losses             | `nn.MSELoss`, `nn.CrossEntropyLoss`, `nn.BCELoss` |
| Optimizers         | `optim.SGD`, `optim.Adam`, `optim.AdamW` |
| Parameters         | `model.parameters()`, `model.state_dict()` |
| Modes              | `model.train()` / `model.eval()` |
| Functional         | `F.relu`, `F.softmax`, `F.mse_loss`, ... |

## Save / load

- **cpp backend**: `model.save("model.json")` / `mznn.load("model.json")` — a
  versioned, portable JSON shared across all languages (train in Python,
  predict in JS/Java/Julia/C++).
- **torch backend**: `model.save("model.pt")` / `model.load("model.pt")` —
  native PyTorch state dict (load into the same architecture).

## Tests

```bash
python tests/test_python.py            # C++ backend (16 tests)
python tests/test_torch_backend.py     # real-PyTorch backend (15 tests)
```
