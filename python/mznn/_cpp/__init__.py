# mznn — C++ engine backend bundle.
# Exposes the PyTorch-like `nn` / `optim` / `loss` / `functional` namespaces
# implemented over the single C++ engine (via ctypes -> C API).
from . import module
from . import loss
from . import optim
from . import functional

# build a namespace object with __getattr__ so the top-level dispatchers can
# forward attribute access to whichever backend is active.
class _NS:
    def __init__(self, **kw):
        self._d = kw
    def __getattr__(self, name):
        try:
            return self._d[name]
        except KeyError:
            raise AttributeError(name)
    def __dir__(self):
        return sorted(self._d)
    def __repr__(self):
        return "mznn (C++ engine backend)"

# combine module + loss into the `nn` namespace (matching torch.nn + losses)
_nn = {}
for _n in ("Module", "Parameter", "Sequential", "Linear", "Dropout",
           "ReLU", "LeakyReLU", "Tanh", "Sigmoid", "ELU", "GELU", "SiLU",
           "Swish", "Softmax"):
    _nn[_n] = getattr(module, _n)
for _n in ("MSELoss", "CrossEntropyLoss", "BCELoss"):
    _nn[_n] = getattr(loss, _n)
nn = _NS(**_nn)

optim_ns = {}
for _n in ("SGD", "Adam", "AdamW", "Optimizer"):
    optim_ns[_n] = getattr(optim, _n)
optim = _NS(**optim_ns)

loss_ns = {}
for _n in ("Loss", "MSELoss", "CrossEntropyLoss", "BCELoss"):
    loss_ns[_n] = getattr(loss, _n)
loss = _NS(**loss_ns)

functional_ns = {}
for _n in ("sigmoid", "tanh", "relu", "softmax",
           "mse_loss", "cross_entropy", "binary_cross_entropy"):
    functional_ns[_n] = getattr(functional, _n)
functional = _NS(**functional_ns)

# top-level helpers
def save(model, path):
    return model.save(path)

def load(path, cls=None):
    cls = cls or module.Sequential
    model = cls()
    return model.load(path)

def parameters(model):
    return model.parameters()

# keep the C++ Tensor reachable
from .tensor import Tensor  # noqa: E402

__all__ = ["nn", "optim", "loss", "functional", "save", "load", "parameters", "Tensor"]
