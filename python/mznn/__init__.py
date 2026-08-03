# mznn — a lightweight, PyTorch-like neural network library.
# Multi-language, single-engine: all computation happens in the C++ core;
# the Python package is a thin, PyTorch-flavoured frontend on top of it.
import numpy as np
from . import _lib
from .tensor import Tensor
from . import functional

# PyTorch-style namespaces
from . import nn
from . import optim
from . import functional as F

__version__ = _lib.version()

try:
    __core_version__ = _lib.version()
except Exception:  # pragma: no cover
    __core_version__ = "unknown"

# Re-export a few things at top level for convenience
from .module import Sequential, Linear, Module, Parameter, Dropout


def save(model, path):
    """Save a model (nn.Sequential) to a portable JSON file."""
    return model.save(path)


def load(path, cls=None):
    """Load a model from a JSON file created by save()."""
    from .module import Sequential
    cls = cls or Sequential
    model = cls()
    return model.load(path)


def parameters(model):
    return model.parameters()


__all__ = [
    "Tensor", "nn", "optim", "F", "functional",
    "save", "load", "parameters",
    "Sequential", "Linear", "Module", "Parameter", "Dropout",
    "__version__",
]
