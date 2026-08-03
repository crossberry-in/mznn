# mznn (Python frontend)

A lightweight, **PyTorch-like** neural network library. All computation runs in
the single C++ engine (`core/build/libmznn.so`); this package is a thin,
familiar frontend on top of it.

## Install

```bash
# 1. build the engine once
cd core && make

# 2. use the package directly from the repo
cd python && pip install -e .        # optional, or just set PYTHONPATH=python
```

## Quick start

```python
import numpy as np
from mznn import nn, optim

X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=np.float64)
y = np.array([[0],[1],[1],[0]], dtype=np.float64)

model = nn.Sequential(
    nn.Linear(2, 8),
    nn.Tanh(),
    nn.Linear(8, 1),
)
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

## API (mirrors PyTorch)

| Concept            | mznn |
|--------------------|------|
| Modules            | `nn.Linear`, `nn.ReLU`, `nn.Tanh`, `nn.Sigmoid`, `nn.GELU`, `nn.SiLU`, `nn.Softmax`, `nn.Dropout`, `nn.Sequential` |
| Losses             | `nn.MSELoss`, `nn.CrossEntropyLoss`, `nn.BCELoss` |
| Optimizers         | `optim.SGD`, `optim.Adam`, `optim.AdamW` |
| Parameters         | `model.parameters()`, `model.state_dict()`, `Parameter.data`/`.grad` |
| Modes              | `model.train()` / `model.eval()` |
| Serialization      | `model.save(path)` / `mznn.load(path)` (portable JSON) |
| Functional         | `F.relu`, `F.softmax`, `F.mse_loss`, ... |

The saved JSON is the **shared cross-language format**: train in Python, load
and predict in C++ / JavaScript / Julia / Mozhi.
