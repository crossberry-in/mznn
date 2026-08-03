"""Nonlinear regression with AdamW + GELU (PyTorch style)."""
import numpy as np
from mznn import nn, optim

x = np.linspace(-3, 3, 200, dtype=np.float64).reshape(-1, 1)
y = np.sin(x) + 0.05 * np.random.default_rng(0).normal(size=x.shape)

model = nn.Sequential(
    nn.Linear(1, 32),
    nn.GELU(),
    nn.Linear(32, 32),
    nn.GELU(),
    nn.Linear(32, 1),
)
criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)

model.train()
for epoch in range(2000):
    loss = criterion(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 400 == 0:
        print(f"epoch {epoch+1:4d}  loss = {loss.item():.6f}")

model.eval()
pred = model(x).numpy()
mse = float(np.mean((pred - y) ** 2))
print(f"final MSE on train set: {mse:.6f}  (should be small, ~0.003)")
