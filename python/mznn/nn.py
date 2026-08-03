# mznn — `nn` namespace (PyTorch-like modules + losses).
# Dispatches to the active backend: C++ engine (default) or real PyTorch.
from . import backend


def _ns():
    if backend.current() == "torch":
        from ._torch import nn as _t
        return _t
    from ._cpp import nn as _c
    return _c


def __getattr__(name):
    ns = _ns()
    if hasattr(ns, name):
        return getattr(ns, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(dir(_ns()))


__all__ = ["Sequential", "Module", "Parameter", "Linear", "Dropout",
           "ReLU", "LeakyReLU", "Tanh", "Sigmoid", "ELU", "GELU", "SiLU",
           "Swish", "Softmax", "MSELoss", "CrossEntropyLoss", "BCELoss"]
