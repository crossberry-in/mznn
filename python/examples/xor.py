"""Train XOR with mznn, written in a PyTorch-like style.

The model, loss and optimizer all run inside the shared C++ engine; this file
only drives the loop. It reads almost exactly like a beginner PyTorch tutorial.
"""
from mznn import nn, optim

# --- data -----------------------------------------------------------------
X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [[0], [1], [1], [0]]

# --- model -----------------------------------------------------------------
model = nn.Sequential(
    nn.Linear(2, 8),
    nn.Tanh(),
    nn.Linear(8, 1),
)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.02)

print(model)
print(f"parameters: {len(model.parameters())}")
for name, p in model.state_dict().items():
    print(f"  {name}: {p.shape}")

# --- training loop -----------------------------------------------------------
model.train()
for epoch in range(3000):
    pred = model(X)                 # forward  -> Tensor (attached to model)
    loss = criterion(pred, y)       # compute loss + its gradient in the engine
    optimizer.zero_grad()
    loss.backward()                 # backprop through the engine
    optimizer.step()                # update weights

    if (epoch + 1) % 500 == 0:
        print(f"epoch {epoch+1:4d}  loss = {loss.item():.6f}")

# --- evaluation --------------------------------------------------------------
model.eval()
with_pred = model(X)
for (a, b), p in zip(X, with_pred.numpy()):
    print(f"XOR({a},{b}) -> {p[0]:+.3f}  (expected {y[X.index([a,b])][0]})")
acc = sum(int(p[0] > 0.5) == y[i][0] for i, p in enumerate(with_pred.numpy()))
print(f"accuracy: {acc}/4")
