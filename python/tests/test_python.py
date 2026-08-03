"""mznn Python-frontend test suite (runs against the C++ engine)."""
import os
import numpy as np
import mznn
from mznn import nn, optim, F
from mznn import Tensor

OK = 0
def check(cond, msg):
    global OK
    if not cond:
        raise AssertionError("FAIL: " + msg)
    OK += 1
    print(f"  ok - {msg}")

def test_xor():
    print("[test] XOR (Adam + MSE)")
    X = [[0,0],[0,1],[1,0],[1,1]]
    y = [[0],[1],[1],[0]]
    model = nn.Sequential(nn.Linear(2,8), nn.Tanh(), nn.Linear(8,1))
    opt = optim.Adam(model.parameters(), lr=0.02)
    for _ in range(1500):
        pred = model(X); loss = nn.MSELoss()(pred, y)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    acc = sum(int(model(X).numpy()[i][0] > 0.5) == y[i][0] for i in range(4))
    check(acc == 4, "XOR accuracy 4/4")
    check(np.ndim(model(X).numpy()) == 2, "output is 2D")

def test_multiclass_crossentropy():
    print("[test] 3-class classification (CrossEntropyLoss + softmax)")
    rng = np.random.default_rng(0)
    X, y = [], []
    for c in range(3):
        for _ in range(50):
            ang = c * 2*np.pi/3 + rng.normal(0, 0.3)
            r = 1.0 + rng.normal(0, 0.15)
            X.append([r*np.cos(ang), r*np.sin(ang)])
            y.append([c])
    X = np.array(X, dtype=np.float64); y = np.array(y, dtype=np.float64)
    model = nn.Sequential(
        nn.Linear(2, 12), nn.ReLU(),
        nn.Linear(12, 3), nn.Softmax())
    opt = optim.Adam(model.parameters(), lr=0.02)
    for ep in range(800):
        pred = model(X); loss = nn.CrossEntropyLoss()(pred, y)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    pred = model(X).numpy()
    pred_cls = np.argmax(pred, axis=1)
    acc = float(np.mean(pred_cls == y[:, 0]))
    print(f"    accuracy = {acc:.3f}")
    check(acc > 0.97, "cross-entropy classifier converged")

def test_sgd_and_adamw():
    print("[test] SGD+momentum and AdamW optimizers")
    for Opt in (optim.SGD, optim.AdamW):
        model = nn.Sequential(nn.Linear(2,6), nn.Tanh(), nn.Linear(6,1))
        kwargs = dict(lr=0.02, momentum=0.9) if Opt is optim.SGD else dict(lr=0.02)
        opt = Opt(model.parameters(), **kwargs)
        X = [[0,0],[0,1],[1,0],[1,1]]; y = [[0],[1],[1],[0]]
        for _ in range(2000):
            loss = nn.MSELoss()(model(X), y)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        acc = sum(int(model(X).numpy()[i][0] > 0.5) == y[i][0] for i in range(4))
        check(acc == 4, f"{type(opt).__name__} XOR 4/4")

def test_parameters_update():
    print("[test] parameter access and update")
    model = nn.Sequential(nn.Linear(3,2), nn.ReLU())
    ps = model.parameters()
    check(len(ps) == 2, "two parameters (weight + bias)")
    w0 = ps[0].data.copy()
    # update in place via .data setter
    ps[0].data = w0 * 2.0
    check(np.allclose(model.parameters()[0].data, w0*2.0), ".data setter updates engine")
    sd = model.state_dict()
    check("0.weight" in sd and sd["0.weight"].shape == (2,3), "state_dict keys/shapes")

def test_save_load():
    print("[test] save / load (portable JSON)")
    import tempfile
    model = nn.Sequential(nn.Linear(2,4), nn.Tanh(), nn.Linear(4,1))
    model.train()
    for _ in range(100):
        loss = nn.MSELoss()(model([[0,0],[1,1]]), [[0],[0]])
        loss.backward()
        # note: no optimizer, grads accumulate; just to have nonzero grads
        model.zero_grad()
    params = [p.data.copy() for p in model.parameters()]
    path = os.path.join(tempfile.mkdtemp(), "m.json")
    mznn.save(model, path)
    loaded = mznn.load(path)
    params2 = [p.data.copy() for p in loaded.parameters()]
    check(all(np.allclose(a,b) for a,b in zip(params, params2)), "save/load preserves weights")
    # portability: JSON should be valid and contain format marker
    with open(path) as f:
        js = f.read()
    check('"format":"mznn"' in js or '"format": "mznn"' in js, "json format marker present")

def test_functional():
    print("[test] functional module")
    o = F.relu(Tensor([-1.0, 2.0]))
    check(np.allclose(o.numpy().ravel(), [0.0, 2.0]), "F.relu")
    s = F.softmax(np.array([[1.0,2.0,3.0]]))
    check(abs(s.numpy().sum() - 1.0) < 1e-9, "F.softmax sums to 1")
    loss = F.mse_loss(Tensor([[1.0]]), Tensor([[3.0]]))
    check(abs(loss.item() - 4.0) < 1e-9, "F.mse_loss value")

def test_numerical_gradient():
    print("[test] numerical gradient check through Python")
    model = nn.Sequential(nn.Linear(2,3), nn.ReLU(), nn.Linear(3,1))
    model.eval()
    X = np.array([[0.3,-0.5],[1.0,0.7]])
    y = np.array([[0.6],[-0.2]])
    loss = nn.MSELoss()(model(X), y)
    model.zero_grad(); loss.backward()
    ana = np.concatenate([p.grad.ravel() for p in model.parameters()])
    params = model.parameters()
    # numeric
    num = []
    h = 1e-5
    for p in params:
        orig = p.data.copy()
        g = np.zeros_like(orig, dtype=np.float64)
        for idx in np.ndindex(orig.shape):
            plus = orig.copy(); plus[idx]+=h
            minus = orig.copy(); minus[idx]-=h
            p.data = plus; lp = nn.MSELoss()(model(X), y).item()
            p.data = minus; lm = nn.MSELoss()(model(X), y).item()
            g[idx] = (lp-lm)/(2*h)
        p.data = orig
        num.append(g.ravel())
    num = np.concatenate(num)
    err = np.max(np.abs(ana - num))
    print(f"    max gradient error = {err:.2e}")
    check(err < 1e-5, "Python numerical gradient check passes")

def test_dropout_modes():
    print("[test] dropout train/eval modes")
    model = nn.Sequential(nn.Linear(1,8), nn.Dropout(0.5), nn.Linear(8,1))
    x = Tensor(np.ones((4,1)))
    model.train()
    t1 = model(x).numpy(); t2 = model(x).numpy()
    check(not np.allclose(t1, t2), "dropout active in train()")
    model.eval()
    e1 = model(x).numpy(); e2 = model(x).numpy()
    check(np.allclose(e1, e2), "dropout deterministic in eval()")

if __name__ == "__main__":
    test_xor()
    test_multiclass_crossentropy()
    test_sgd_and_adamw()
    test_parameters_update()
    test_save_load()
    test_functional()
    test_numerical_gradient()
    test_dropout_modes()
    print(f"\nALL {OK} PYTHON TESTS PASSED")
