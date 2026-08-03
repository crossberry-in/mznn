# mznn — functional module (torch.nn.functional analog)
# Stateless functions. For activations these mirror the layer modules; for
# losses they return the scalar loss directly (gradient available via the
# engine if a model is attached).
import numpy as np
from .. import _lib
from .tensor import Tensor
from .loss import Loss

def _np(x):
    return x.numpy() if isinstance(x, Tensor) else np.asarray(x, dtype=np.float64)


_SIGMOID = lambda x: 1.0 / (1.0 + np.exp(-_np(x)))
_TANH = lambda x: np.tanh(_np(x))
_RELU = lambda x: np.maximum(_np(x), 0.0)


def sigmoid(x): return Tensor(_SIGMOID(x))


def tanh(x): return Tensor(_TANH(x))


def relu(x): return Tensor(_RELU(x))


def softmax(x, axis=-1):
    a = _np(x)
    e = np.exp(a - np.max(a, axis=axis, keepdims=True))
    return Tensor(e / np.sum(e, axis=axis, keepdims=True))


def mse_loss(output, target, reduction="mean"):
    return _criterion("mse", output, target)


def cross_entropy(output, target):
    return _criterion("cross_entropy", output, target)


def binary_cross_entropy(output, target):
    return _criterion("binary_cross_entropy", output, target)


def _criterion(kind, output, target):
    lib = _lib.lib()
    if not isinstance(output, Tensor):
        output = Tensor(output)
    target = target if isinstance(target, Tensor) else Tensor(target)
    out = np.ascontiguousarray(output.data, dtype=np.float64)
    tgt = np.ascontiguousarray(target.data, dtype=np.float64)
    grad = np.zeros(out.shape, dtype=np.float64)
    val = np.zeros(1, dtype=np.float64)
    rc = lib.mznn_loss(kind.encode(), _lib._c_double_ptr(out),
                       out.shape[0], out.shape[1],
                       _lib._c_double_ptr(tgt), tgt.shape[0], tgt.shape[1],
                       _lib._c_double_ptr(val), _lib._c_double_ptr(grad))
    _lib.check(rc)
    return Loss(float(val[0]), grad, getattr(output, "_model", None))
