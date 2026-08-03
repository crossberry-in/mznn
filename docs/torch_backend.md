# mznn on the real PyTorch backend

mznn is designed around a single C++ engine, but it also ships an optional
**real-PyTorch backend**. The public API is identical — you just tell mznn which
engine to use:

```python
import mznn
mznn.use_torch()        # run on the actual PyTorch library
from mznn import nn, optim
```

## Why two backends

| | `cpp` (default) | `torch` |
|---|---|---|
| Engine | single C++ core | PyTorch library |
| Autograd | hand-written backprop in C++ | PyTorch's autograd |
| Layer surface | MLP-focused | full `torch.nn` (CNN/RNN/...) |
| Cross-language models | portable JSON, all languages | native `.pt`, Python only |
| Dependencies | none beyond numpy | `pip install torch` |

Both expose the same `nn.Sequential` / `nn.Linear` / `optim.Adam` /
`loss.backward()` API, so examples are literally identical.

## Switching

```python
mznn.available_backends()   # -> ['cpp', 'torch']
mznn.use_torch()
mznn.use_cpp()
```

`examples/backend_switch.py` trains the same XOR model on both and compares
predictions.

## What's exposed on the torch backend

- All the MLP modules mznn documents: `Linear`, `ReLU`, `Tanh`, `Sigmoid`,
  `GELU`, `SiLU/Swish`, `LeakyReLU`, `ELU`, `Softmax`, `Dropout`, `Sequential`.
- A broad torch.nn surface for the "all features" scope: `Conv1d/2d/3d`,
  `ConvTranspose2d`, `MaxPool1d/2d`, `AvgPool1d/2d`, `AdaptiveAvgPool2d`,
  `BatchNorm1d/2d`, `LayerNorm`, `GroupNorm`, `InstanceNorm1d`, `Flatten`,
  `Embedding`, `RNN`, `LSTM`, `GRU`, `PReLU`, `ReLU6`, `Softplus`, `Softsign`,
  `Hardsigmoid`, `Hardtanh`, `Identity`.
- Losses and optimizers backed by `torch.nn.functional` and `torch.optim`.

## Semantics kept compatible

- `CrossEntropyLoss` works on **softmax probabilities** with integer class
  targets — matching the C++ engine, so existing mznn examples run unchanged.
- `model(x)` accepts numpy arrays; returns a tensor wrapper with `.numpy()`,
  `.item()`, `.tolist()`.
- `loss.backward()` triggers real PyTorch autograd.

## Save / load note

The torch backend saves a **native PyTorch state dict** (`.pt`). Load into the
same architecture. The *portable JSON* format is a property of the C++ engine
and is what lets a model move between Python/JS/Java/Julia/C++.

## See also

- `examples/cnn_mnistlike.py` — a small CNN on the torch backend.
- `examples/backend_switch.py` — same model on both backends.
