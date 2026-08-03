# mznn Tutorial — a beginner PyTorch-style guide

This guide teaches the PyTorch-shaped API and, along the way, what actually
happens inside the engine. All code below runs in Python; the same concepts
hold for JavaScript, Julia and Mozhi.

## 1. Your first model: XOR

```python
import numpy as np
from mznn import nn, optim

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
y = np.array([[0], [1], [1], [0]], dtype=np.float64)

# Compose layers the PyTorch way
model = nn.Sequential(
    nn.Linear(2, 8),   # 2 features -> 8 hidden
    nn.Tanh(),          # activation
    nn.Linear(8, 1),    # 8 -> 1 output
)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.02)

model.train()
for epoch in range(2000):
    pred = model(X)                  # forward
    loss = criterion(pred, y)        # loss value + gradient (in the engine)
    optimizer.zero_grad()            # clear stale gradients
    loss.backward()                  # backprop (fills parameter .grad)
    optimizer.step()                 # Adam updates the weights

model.eval()
print(model(X).numpy().round(2))
```

Reads like a PyTorch tutorial, but every line is talking to the C++ engine
through a thin `ctypes` binding. `loss.backward()` is the bridge between the
loss's gradient and the model's backward pass.

## 2. What each call does internally

- `nn.Linear(2, 8)` creates a **Linear module** in the engine with a weight of
  shape `[8, 2]` and a bias of shape `[8, 1]`.
- `model(X)` runs `y = x W^T + b` then `tanh`, then the second layer — all in
  `core`. It returns a `Tensor` that remembers it came from `model`.
- `criterion(pred, y)` computes `MSE = mean((pred-y)^2)` **and** the gradient
  `dL/dpred = 2(pred-y)/N` in the engine.
- `loss.backward()` sends that gradient back through the layers (chain rule),
  accumulating `weight.grad` and `bias.grad`.
- `optimizer.step()` uses those grads to update the weights.
- `model.train()` / `model.eval()` toggle dropout and any train-only behaviour.

## 3. Inspecting and updating parameters

```python
for i, p in enumerate(model.parameters()):
    print(i, tuple(p.shape), p.data, p.grad)   # data & gradient

# read / write directly
model.parameters()[0].data = model.parameters()[0].data * 2.0

# PyTorch-style state dict
sd = model.state_dict()
model.load_state_dict(sd)
```

## 4. Save and load — portably

```python
import mznn
mznn.save(model, "model.json")        # versioned, human-readable JSON
model2 = mznn.load("model.json")

# Load the SAME file from JavaScript / Julia / C++.
```

Because the format is plain JSON with a version, a model trained in Python can
be loaded verbatim in JavaScript and used for inference.

## 5. Losses and classification

```python
# Binary classification
criterion = nn.BCELoss()

# Multi-class (output layer uses Softmax; targets are class indices)
model = nn.Sequential(nn.Linear(2, 12), nn.ReLU(), nn.Linear(12, 3), nn.Softmax())
criterion = nn.CrossEntropyLoss()
```

## 6. Optimizers

```python
from mznn import optim

optim.SGD(model.parameters(), lr=0.05)              # plain SGD
optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
optim.Adam(model.parameters(), lr=0.001)            # adaptive
optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-2)  # decoupled decay
```

## 7. Regularization

```python
import mznn

# Dropout (active in train(), identity in eval())
model = nn.Sequential(nn.Linear(2, 8), nn.Dropout(0.5), nn.Linear(8, 1))
model.train()   # dropout scales & masks
model.eval()    # dropout is disabled

# Weight decay / L2 is a per-optimizer option (see optimizer constructors).
```

## 8. Gradient checking

The engine implements backprop by hand; to be confident it's right you can
compare against numerical gradients. mznn's own test suite does exactly this
and the mismatch is `< 1e-5`. (See `python/tests/test_python.py`.)

## Where to go next

- `python/examples/` — XOR, multi-class classification, regression.
- `docs/architecture.md` — how the C++ core and the C API are put together.
- `core/tests/test_core.cpp` — the engine's self-tests (gradient check, XOR,
  serialization).
