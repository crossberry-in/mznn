# mznn — Loss functions (torch.nn.MSELoss, CrossEntropyLoss, BCELoss analog)
# A criterion computes the scalar loss and its gradient w.r.t. the model
# output *inside the engine*, then returns a Loss whose .backward() sends
# that gradient through the model — mirroring loss.backward() in PyTorch.
import numpy as np
from .. import _lib
from .tensor import Tensor


class Loss:
    """Holds the scalar value and gradient; backward() backprops into model."""
    def __init__(self, value, grad, model):
        self._value = value
        self._grad = grad
        self._model = model

    def item(self):
        return float(self._value)

    def backward(self):
        if self._model is None:
            raise RuntimeError("loss was not produced by a model output")
        self._model._backward(self._grad)

    def __float__(self):
        return self._value

    def __repr__(self):
        return f"Loss(value={self._value:.6f})"


class _Criterion:
    _kind = "mse"

    def __init__(self, reduction="mean"):
        self.reduction = reduction

    def __call__(self, output, target):
        lib = _lib.lib()
        if not isinstance(output, Tensor):
            output = Tensor(output)
        target = target if isinstance(target, Tensor) else Tensor(target)
        out = np.ascontiguousarray(output.data, dtype=np.float64)
        tgt = np.ascontiguousarray(target.data, dtype=np.float64)
        grad = np.zeros(out.shape, dtype=np.float64)
        val = np.zeros(1, dtype=np.float64)
        rc = lib.mznn_loss(
            self._kind.encode(), _lib._c_double_ptr(out),
            out.shape[0], out.shape[1],
            _lib._c_double_ptr(tgt), tgt.shape[0], tgt.shape[1],
            _lib._c_double_ptr(val), _lib._c_double_ptr(grad))
        _lib.check(rc)
        return Loss(float(val[0]), grad, getattr(output, "_model", None))

    def __repr__(self):
        return f"{type(self).__name__}()"


class MSELoss(_Criterion):
    _kind = "mse"

class CrossEntropyLoss(_Criterion):
    _kind = "cross_entropy"

class BCELoss(_Criterion):
    _kind = "binary_cross_entropy"
