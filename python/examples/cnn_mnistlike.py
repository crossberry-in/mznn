"""Small CNN on a synthetic MNIST-like task — runs on the real-PyTorch backend.

This uses the broader torch.nn surface (Conv2d, MaxPool2d, Flatten) that the
torch backend exposes for the "all features" scope. The C++ engine remains
MLP-focused; use this example with the torch backend.
"""
import numpy as np
import mznn
mznn.use_torch()
from mznn import nn, optim  # noqa: E402

# synthetic "digits": 5x5 blobs in 28x28 images, 10 classes
rng = np.random.default_rng(0)
def make_sample(label):
    img = np.zeros((1, 28, 28), dtype=np.float64)
    cy, cx = 6 + (label % 5) * 4, 6 + (label // 5) * 4
    img[0, cy-2:cy+3, cx-2:cx+3] = 1.0
    img += 0.05 * rng.normal(size=img.shape)
    return img

X = np.stack([make_sample(l) for l in range(10) for _ in range(40)])
y = np.array([[l] for l in range(10) for _ in range(40)], dtype=np.float64)

model = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 14x14
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 7x7
    nn.Flatten(),
    nn.Linear(16 * 7 * 7, 64), nn.ReLU(),
    nn.Linear(64, 10),
    nn.Softmax(),
)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

model.train()
for epoch in range(400):
    loss = criterion(model(X), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 100 == 0:
        print(f"epoch {epoch+1:3d}  loss = {loss.item():.5f}")

model.eval()
pred = model(X).numpy()
acc = float(np.mean(np.argmax(pred, axis=1) == y[:, 0]))
print(f"CNN accuracy: {acc:.3f}")
