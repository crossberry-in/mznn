"""mznn real-PyTorch backend test suite.
Runs the same PyTorch-like API on the actual torch library.
"""
import os
import tempfile
import numpy as np
import mznn

mznn.use_torch()
assert mznn.current_backend() == "torch", "torch backend active"

from mznn import nn, optim, F  # noqa: E402

OK = 0
def check(cond, msg):
    global OK
    if not cond:
        raise AssertionError("FAIL: " + msg)
    OK += 1
    print(f"  ok - {msg}")

def test_xor():
    print("[torch] XOR (MSE + Adam)")
    X = [[0,0],[0,1],[1,0],[1,1]]; y = [[0],[1],[1],[0]]
    model = nn.Sequential(nn.Linear(2,8), nn.Tanh(), nn.Linear(8,1))
    opt = optim.Adam(model.parameters(), lr=0.02)
    for _ in range(2000):
        loss = nn.MSELoss()(model(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    pred = model(X).numpy()
    acc = sum(int(pred[i][0]>0.5)==y[i][0] for i in range(4))
    check(acc == 4, "XOR accuracy 4/4 on torch")

def test_crossentropy_multiclass():
    print("[torch] 3-class classification (softmax + CrossEntropyLoss)")
    rng = np.random.default_rng(0)
    X, y = [], []
    for c in range(3):
        for _ in range(50):
            ang = c*2*np.pi/3 + rng.normal(0, 0.3)
            r = 1.0 + rng.normal(0, 0.15)
            X.append([r*np.cos(ang), r*np.sin(ang)]); y.append([c])
    X = np.array(X, dtype=np.float64); y = np.array(y, dtype=np.float64)
    model = nn.Sequential(nn.Linear(2,12), nn.ReLU(), nn.Linear(12,3), nn.Softmax())
    opt = optim.Adam(model.parameters(), lr=0.02)
    for _ in range(600):
        loss = nn.CrossEntropyLoss()(model(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    acc = float(np.mean(np.argmax(model(X).numpy(), axis=1) == y[:,0]))
    print(f"    accuracy = {acc:.3f}")
    check(acc > 0.97, "cross-entropy classifier converged on torch")

def test_optimizers():
    print("[torch] SGD+momentum and AdamW")
    for name, optcls, kw in [
        ("SGD", optim.SGD, dict(lr=0.05, momentum=0.9)),
        ("AdamW", optim.AdamW, dict(lr=0.02)),
    ]:
        model = nn.Sequential(nn.Linear(2,6), nn.Tanh(), nn.Linear(6,1))
        o = optcls(model.parameters(), **kw)
        X = [[0,0],[0,1],[1,0],[1,1]]; y = [[0],[1],[1],[0]]
        for _ in range(2000):
            loss = nn.MSELoss()(model(X), y)
            o.zero_grad(); loss.backward(); o.step()
        model.eval()
        acc = sum(int(model(X).numpy()[i][0]>0.5)==y[i][0] for i in range(4))
        check(acc == 4, f"{name} XOR 4/4 on torch")

def test_regression_gelu():
    print("[torch] nonlinear regression (GELU + AdamW)")
    x = np.linspace(-3,3,150,dtype=np.float64).reshape(-1,1)
    y = np.sin(x) + 0.05*np.random.default_rng(0).normal(size=x.shape)
    model = nn.Sequential(nn.Linear(1,32), nn.GELU(), nn.Linear(32,1))
    o = optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
    for _ in range(1500):
        loss = nn.MSELoss()(model(x), y)
        o.zero_grad(); loss.backward(); o.step()
    mse = float(np.mean((model(x).numpy()-y)**2))
    print(f"    train MSE = {mse:.5f}")
    check(mse < 0.01, "regression fits on torch")

def test_save_load():
    print("[torch] save / load (native .pt)")
    model = nn.Sequential(nn.Linear(2,4), nn.Tanh(), nn.Linear(4,1))
    path = os.path.join(tempfile.mkdtemp(), "m.pt")
    model.save(path)
    # torch backend saves a native .pt state_dict; load into the same architecture
    model2 = nn.Sequential(nn.Linear(2,4), nn.Tanh(), nn.Linear(4,1))
    model2.load(path)
    p1 = [p.detach().numpy().copy() for p in model.parameters()]
    p2 = [p.detach().numpy().copy() for p in model2.parameters()]
    check(all(np.allclose(a,b) for a,b in zip(p1,p2)), "torch save/load preserves weights")

def test_cnn_rnn():
    print("[torch] CNN and RNN modules construct & forward (all-features scope)")
    cnn = nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Flatten(), nn.Linear(8*13*13, 10))
    img = np.zeros((2,1,28,28), dtype=np.float64)
    out = cnn(img)
    check(out.shape == (2,10), "CNN forward produces (2,10)")

    lstm = nn.Sequential(nn.Flatten(), nn.Linear(28*28, 16), nn.ReLU(),
                         nn.Linear(16, 10))
    check(lstm(img).shape == (2,10), "MLP after flatten works")

    # LSTM layer exists and runs on a sequence (raw torch module: pass tensors)
    import torch
    rnn = nn.LSTM(4, 8, batch_first=True)
    seq = torch.tensor(np.random.default_rng(0).normal(size=(2, 5, 4)), dtype=torch.float32)
    o = rnn(seq)
    check(o[0].shape == (2,5,8), "LSTM forward shape")

def test_functional():
    print("[torch] functional module")
    import torch
    o = F.relu(torch.tensor([-1.0, 2.0]))
    check(np.allclose(o.numpy(), [0.0, 2.0]), "F.relu on torch")
    s = F.softmax(np.array([[1.0,2.0,3.0]]))
    check(abs(float(s.sum())-1.0) < 1e-6, "F.softmax sums to 1")
    loss = F.mse_loss(torch.tensor([[1.0]]), torch.tensor([[3.0]]))
    check(abs(float(loss.item()) - 4.0) < 1e-6, "F.mse_loss value")

def test_parameters_and_modes():
    print("[torch] parameters, state_dict, train/eval")
    model = nn.Sequential(nn.Linear(3,2), nn.Dropout(0.5))
    check(len(list(model.parameters())) == 2, "two parameter tensors")
    sd = model.state_dict()
    check("0.weight" in sd, "state_dict has 0.weight")
    model.train(); model.eval()
    check(model.training == False, "eval() toggles training flag")

if __name__ == "__main__":
    test_xor()
    test_crossentropy_multiclass()
    test_optimizers()
    test_regression_gelu()
    test_save_load()
    test_cnn_rnn()
    test_functional()
    test_parameters_and_modes()
    print(f"\nALL {OK} TORCH-BACKEND TESTS PASSED")
