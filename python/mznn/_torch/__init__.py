# mznn — Real-PyTorch backend.
#
# This backend runs mznn's PyTorch-like API on the *actual* PyTorch library:
# torch.nn modules, torch.optim optimizers and torch's autograd power
# `loss.backward()`. The user-facing code is identical to the C++ backend:
#
#   import mznn
#   mznn.use_torch()
#   from mznn import nn, optim
#   model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
#   ...
#
# Requires `pip install torch`.
from __future__ import annotations

import torch
import torch.nn as tnn
import torch.nn.functional as TF
import numpy as np

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_tensor(x, dtype=torch.float32):
    if isinstance(x, torch.Tensor):
        return x.to(dtype) if x.is_floating_point() else x
    return torch.from_numpy(np.asarray(x, dtype=np.float64)).to(dtype)


def _to_numpy(t):
    return t.detach().cpu().numpy()


class _NS:
    """Simple namespace with __getattr__, __dir__."""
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
        return "mznn (real PyTorch backend)"


class TOut:
    """Model-output wrapper. `.data` is the autograd tensor (for loss);
    `.numpy()` / `.item()` / `.tolist()` give plain results."""
    def __init__(self, t):
        self._t = t
    @property
    def data(self):
        return self._t
    @property
    def shape(self):
        return tuple(self._t.shape)
    @property
    def ndim(self):
        return self._t.dim()
    @property
    def dtype(self):
        return self._t.dtype
    def numpy(self):
        return _to_numpy(self._t)
    def detach(self):
        return TOut(self._t.detach())
    def item(self):
        return float(self._t.detach().item())
    def tolist(self):
        return self._t.detach().tolist()
    def __getitem__(self, k):
        return self._t[k]
    def __repr__(self):
        return f"Tensor(shape={tuple(self._t.shape)}, dtype={self._t.dtype})"


class Loss:
    """Scalar loss with `.item()` and `.backward()` (via torch autograd)."""
    def __init__(self, t):
        self._t = t
    def item(self):
        return float(self._t.detach().item())
    def __float__(self):
        return self.item()
    def backward(self):
        self._t.backward()
    def __repr__(self):
        return f"Loss(value={self.item():.6f})"


# ---------------------------------------------------------------------------
# nn
# ---------------------------------------------------------------------------
class Sequential(tnn.Sequential):
    """mznn Sequential backed by torch.nn.Sequential."""
    def forward(self, x):
        return TOut(super().forward(_to_tensor(x)))
    def train(self, mode=True):
        return super().train(mode)
    def eval(self):
        return super().eval()
    def to_json(self):
        raise NotImplementedError(
            "torch backend saves native .pt files; use save()/load() instead of JSON")
    def save(self, path):
        torch.save(self.state_dict(), path)
        return path
    def load(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.load_state_dict(sd)
        return self
    def __repr__(self):
        return super().__repr__()


class Module(tnn.Module):
    pass


class Parameter(tnn.Parameter):
    pass


# torch.nn layer modules (broad surface for the "all features" scope)
Linear = tnn.Linear
Dropout = tnn.Dropout
ReLU = tnn.ReLU
LeakyReLU = tnn.LeakyReLU
Tanh = tnn.Tanh
Sigmoid = tnn.Sigmoid
ELU = tnn.ELU
GELU = tnn.GELU
SiLU = tnn.SiLU
Swish = tnn.SiLU
class Softmax(tnn.Softmax):
    def __init__(self, dim=-1):
        super().__init__(dim=dim)


ReLU6 = tnn.ReLU6
Softplus = tnn.Softplus
Softsign = tnn.Softsign
Hardsigmoid = tnn.Hardsigmoid
Hardtanh = tnn.Hardtanh
PReLU = tnn.PReLU
BatchNorm1d = tnn.BatchNorm1d
BatchNorm2d = tnn.BatchNorm2d
LayerNorm = tnn.LayerNorm
GroupNorm = tnn.GroupNorm
InstanceNorm1d = tnn.InstanceNorm1d
Conv1d = tnn.Conv1d
Conv2d = tnn.Conv2d
Conv3d = tnn.Conv3d
ConvTranspose2d = tnn.ConvTranspose2d
MaxPool1d = tnn.MaxPool1d
MaxPool2d = tnn.MaxPool2d
AvgPool1d = tnn.AvgPool1d
AvgPool2d = tnn.AvgPool2d
AdaptiveAvgPool2d = tnn.AdaptiveAvgPool2d
Flatten = tnn.Flatten
Embedding = tnn.Embedding
RNN = tnn.RNN
LSTM = tnn.LSTM
GRU = tnn.GRU
Identity = tnn.Identity


# ---- losses (kept compatible with mznn semantics) --------------------------
class _Criterion:
    def __init__(self, reduction="mean"):
        self.reduction = reduction

    def _out(self, output, target):
        o = output.data if isinstance(output, (TOut,)) else output
        t = target.data if isinstance(target, (TOut,)) else target
        return _to_tensor(o), _to_tensor(t)


class MSELoss(_Criterion):
    def __call__(self, output, target):
        o, t = self._out(output, target)
        return Loss(TF.mse_loss(o, t, reduction=self.reduction))


class BCELoss(_Criterion):
    def __call__(self, output, target):
        o, t = self._out(output, target)
        return Loss(TF.binary_cross_entropy(o, t, reduction=self.reduction))


class CrossEntropyLoss(_Criterion):
    """Cross entropy over *softmax probabilities* with integer class targets
    (matches the mznn engine's semantics, so existing mznn examples run
    unchanged on the torch backend)."""
    def __call__(self, output, target):
        o, t = self._out(output, target)
        probs = o
        idx = t.reshape(-1).long().clamp(0, probs.shape[1] - 1)
        eps = 1e-12
        row = torch.arange(probs.shape[0], device=probs.device)
        p = probs[row, idx].clamp(min=eps)
        loss = -p.log().mean()
        return Loss(loss)


# ---------------------------------------------------------------------------
# optim (torch.optim backed)
# ---------------------------------------------------------------------------
class _Opt:
    def __init__(self, o):
        self._o = o
    @property
    def param_groups(self):
        return self._o.param_groups
    @property
    def defaults(self):
        return self._o.defaults
    def step(self):
        self._o.step()
    def zero_grad(self, set_to_none=False):
        self._o.zero_grad(set_to_none)


def SGD(params, lr=0.01, momentum=0.0, weight_decay=0.0):
    return _Opt(torch.optim.SGD(params, lr=lr, momentum=momentum,
                                weight_decay=weight_decay))


def Adam(params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
    return _Opt(torch.optim.Adam(params, lr=lr, betas=betas, eps=eps,
                                 weight_decay=weight_decay))


def AdamW(params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
    return _Opt(torch.optim.AdamW(params, lr=lr, betas=betas, eps=eps,
                                  weight_decay=weight_decay))


# ---------------------------------------------------------------------------
# functional (torch.nn.functional backed)
# ---------------------------------------------------------------------------
def sigmoid(x): return TF.sigmoid(_to_tensor(x))
def tanh(x): return TF.tanh(_to_tensor(x))
def relu(x): return TF.relu(_to_tensor(x))
def leaky_relu(x, negative_slope=0.01): return TF.leaky_relu(_to_tensor(x), negative_slope)
def gelu(x): return TF.gelu(_to_tensor(x))
def silu(x): return TF.silu(_to_tensor(x))
def softmax(x, axis=-1): return TF.softmax(_to_tensor(x), dim=axis)
def dropout(x, p=0.5, training=True): return TF.dropout(_to_tensor(x), p, training)


def _to_loss_tensor(x):
    o = x.data if isinstance(x, (TOut,)) else x
    return _to_tensor(o)


def mse_loss(output, target, reduction="mean"):
    return TF.mse_loss(_to_loss_tensor(output), _to_loss_tensor(target), reduction=reduction)


def binary_cross_entropy(output, target):
    return TF.binary_cross_entropy(_to_loss_tensor(output), _to_loss_tensor(target))


def cross_entropy(output, target):
    o = _to_loss_tensor(output)
    t = _to_loss_tensor(target).reshape(-1).long().clamp(0, o.shape[1] - 1)
    eps = 1e-12
    row = torch.arange(o.shape[0], device=o.device)
    return -o[row, t].clamp(min=eps).log().mean()


# ---------------------------------------------------------------------------
# top-level helpers
# ---------------------------------------------------------------------------
def save(model, path):
    return model.save(path)


def load(path, cls=None):
    cls = cls or Sequential
    model = cls()
    return model.load(path)


def parameters(model):
    return model.parameters()


# Build the namespaces the top-level dispatchers use
nn = _NS(
    Sequential=Sequential, Module=Module, Parameter=Parameter, Linear=Linear,
    Dropout=Dropout, ReLU=ReLU, LeakyReLU=LeakyReLU, Tanh=Tanh, Sigmoid=Sigmoid,
    ELU=ELU, GELU=GELU, SiLU=SiLU, Swish=Swish, Softmax=Softmax,
    ReLU6=ReLU6, Softplus=Softplus, Softsign=Softsign, Hardsigmoid=Hardsigmoid,
    Hardtanh=Hardtanh, PReLU=PReLU,
    BatchNorm1d=BatchNorm1d, BatchNorm2d=BatchNorm2d, LayerNorm=LayerNorm,
    GroupNorm=GroupNorm, InstanceNorm1d=InstanceNorm1d,
    Conv1d=Conv1d, Conv2d=Conv2d, Conv3d=Conv3d, ConvTranspose2d=ConvTranspose2d,
    MaxPool1d=MaxPool1d, MaxPool2d=MaxPool2d, AvgPool1d=AvgPool1d, AvgPool2d=AvgPool2d,
    AdaptiveAvgPool2d=AdaptiveAvgPool2d, Flatten=Flatten, Embedding=Embedding,
    RNN=RNN, LSTM=LSTM, GRU=GRU, Identity=Identity,
    MSELoss=MSELoss, CrossEntropyLoss=CrossEntropyLoss, BCELoss=BCELoss,
)

optim = _NS(SGD=SGD, Adam=Adam, AdamW=AdamW)

loss = _NS(Loss=Loss, MSELoss=MSELoss, CrossEntropyLoss=CrossEntropyLoss, BCELoss=BCELoss)

functional = _NS(
    sigmoid=sigmoid, tanh=tanh, relu=relu, leaky_relu=leaky_relu, gelu=gelu,
    silu=silu, softmax=softmax, dropout=dropout,
    mse_loss=mse_loss, binary_cross_entropy=binary_cross_entropy,
    cross_entropy=cross_entropy,
)

Tensor = torch.Tensor

__all__ = ["nn", "optim", "loss", "functional", "save", "load", "parameters", "Tensor"]
