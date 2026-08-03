# mznn — a lightweight, PyTorch-like neural network library.
#
# Two interchangeable backends, one API:
#   - "cpp"   (default) — the single C++ engine (all languages share it)
#   - "torch" — the real PyTorch library (torch.nn / torch.optim / autograd)
#
#   import mznn
#   mznn.use_torch()        # switch to the real-PyTorch backend
#   from mznn import nn, optim
#   ...
from . import backend
from . import nn
from . import optim
from . import loss
from . import functional as F

from ._lib import version as _version

__version__ = _version()


# ---- backend switching ------------------------------------------------------
def use_torch():
    """Run mznn on the real PyTorch library (torch.nn, torch.optim, autograd)."""
    backend.use_torch()


def use_cpp():
    """Run mznn on the single C++ engine (default)."""
    backend.use_cpp()


def current_backend():
    return backend.current()


def available_backends():
    return backend.available_backends()


# ---- top-level dispatch (Tensor, Sequential, Linear, save, load, ...) -------
def __getattr__(name):
    if name in ("Sequential", "Linear", "Module", "Parameter", "Dropout",
                "MSELoss", "CrossEntropyLoss", "BCELoss",
                "ReLU", "LeakyReLU", "Tanh", "Sigmoid", "ELU", "GELU", "SiLU",
                "Swish", "Softmax"):
        return getattr(nn, name)
    if name == "Tensor":
        if backend.current() == "torch":
            return _torch_Tensor()
        from ._cpp import Tensor as T
        return T
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _torch_Tensor():
    from ._torch import Tensor
    return Tensor


def save(model, path):
    return model.save(path)


def load(path, cls=None):
    """Load a model. cls selects the model class (defaults to nn.Sequential)."""
    cls = cls or _sequential_cls()
    model = cls()
    return model.load(path)


def _sequential_cls():
    return getattr(nn, "Sequential")


def parameters(model):
    return model.parameters()


def __dir__():
    return sorted(set(list(globals().keys()) + [
        "nn", "optim", "loss", "F", "Tensor",
        "Sequential", "Linear", "Module", "Parameter", "Dropout",
        "save", "load", "parameters",
        "use_torch", "use_cpp", "current_backend", "available_backends",
    ]))


__all__ = [
    "Tensor", "nn", "optim", "loss", "F",
    "save", "load", "parameters",
    "Sequential", "Linear", "Module", "Parameter", "Dropout",
    "use_torch", "use_cpp", "current_backend", "available_backends",
    "__version__",
]
