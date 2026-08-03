# mznn — `loss` namespace (loss functions). Dispatches to the active backend.
from . import backend


def _ns():
    if backend.current() == "torch":
        from ._torch import loss as _t
        return _t
    from ._cpp import loss as _c
    return _c


def __getattr__(name):
    ns = _ns()
    if hasattr(ns, name):
        return getattr(ns, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(dir(_ns()))


__all__ = ["MSELoss", "CrossEntropyLoss", "BCELoss"]
