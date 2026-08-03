"""Multi-class classification with CrossEntropyLoss + softmax (PyTorch style)."""
import numpy as np
from mznn import nn, optim

# 3 Gaussian clusters on a circle -> 3 classes
rng = np.random.default_rng(0)
X, y = [], []
for c in range(3):
    for _ in range(60):
        ang = c * 2 * np.pi / 3 + rng.normal(0, 0.3)
        r = 1.0 + rng.normal(0, 0.15)
        X.append([r * np.cos(ang), r * np.sin(ang)])
        y.append([c])
X = np.array(X, dtype=np.float64)
y = np.array(y, dtype=np.float64)

model = nn.Sequential(
    nn.Linear(2, 12),
    nn.ReLU(),
    nn.Linear(12, 3),
    nn.Softmax(),
)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.02)

model.train()
for epoch in range(600):
    loss = criterion(model(X), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 150 == 0:
        print(f"epoch {epoch+1:3d}  loss = {loss.item():.6f}")

model.eval()
pred = model(X).numpy()
acc = float(np.mean(np.argmax(pred, axis=1) == y[:, 0]))
print(f"test accuracy: {acc:.3f}")
