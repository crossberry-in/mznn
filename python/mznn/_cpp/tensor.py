# mznn — Tensor
# A thin, numpy-backed tensor. Computation happens in the C++ engine; a
# Tensor here mainly carries data plus an optional back-reference to the
# model that produced it (so loss.backward() knows where to send gradients).
import numpy as np


class Tensor:
    def __init__(self, data, model=None):
        a = np.asarray(data, dtype=np.float64)
        if a.ndim == 1:
            a = a.reshape(-1, 1)
        if a.ndim != 2:
            raise ValueError(
                f"mznn.Tensor expects 1D/2D data, got {a.ndim}D "
                f"with shape {a.shape}")
        self.data = a
        self._model = model  # back-reference used by loss.backward()

    # ---- numpy interop -----------------------------------------------------
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def dtype(self):
        return self.data.dtype

    def numpy(self):
        return self.data

    def item(self):
        return float(self.data.reshape(-1)[0])

    def tolist(self):
        return self.data.tolist()

    def detach(self):
        return Tensor(self.data.copy())

    # ---- basic indexing ----------------------------------------------------
    def __getitem__(self, key):
        return self.data[key]

    def __repr__(self):
        return f"Tensor(shape={tuple(self.shape)}, dtype={self.dtype})"

    # ---- operators (return plain Tensors, no autograd) ---------------------
    def __add__(self, other):
        return Tensor(self.data + _val(other))

    def __sub__(self, other):
        return Tensor(self.data - _val(other))

    def __mul__(self, other):
        return Tensor(self.data * _val(other))

    def __truediv__(self, other):
        return Tensor(self.data / _val(other))

    __radd__ = __add__
    __rmul__ = __mul__


def _val(x):
    return x.data if isinstance(x, Tensor) else x
