"""Run the SAME mznn model on both backends and compare predictions.

Demonstrates mznn's two interchangeable engines:
  - "cpp"   : the single C++ engine (shared by Python/JS/Julia/Mozhi)
  - "torch" : the real PyTorch library (torch.nn / torch.optim / autograd)

The identical training code works for both; you just pick a backend.
"""
import numpy as np
import mznn
from mznn import nn, optim

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [[0], [1], [1], [0]]


def train(backend):
    mznn.use_cpp() if backend == "cpp" else mznn.use_torch()
    model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
    opt = optim.Adam(model.parameters(), lr=0.02)
    for _ in range(1500):
        loss = nn.MSELoss()(model(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return model(X).numpy()


print("available backends:", mznn.available_backends())
pred_cpp = train("cpp")
pred_torch = train("torch")
print("cpp   :", [[round(float(v), 3)] for v in pred_cpp.ravel()])
print("torch :", [[round(float(v), 3)] for v in pred_torch.ravel()])
print("agree :", np.allclose(pred_cpp, pred_torch, atol=0.05))
