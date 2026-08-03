# mznn — nn namespace (torch.nn analog).
# Composes the module and loss definitions into a single `nn` namespace so
# user code reads `from mznn import nn; nn.Linear, nn.Sequential, ...`.
from .module import (
    Module, Parameter, Sequential, Linear, Dropout,
    ReLU, LeakyReLU, Tanh, Sigmoid, ELU, GELU, SiLU, Swish, Softmax,
)
from .loss import MSELoss, CrossEntropyLoss, BCELoss

__all__ = [
    "Module", "Parameter", "Sequential", "Linear", "Dropout",
    "ReLU", "LeakyReLU", "Tanh", "Sigmoid", "ELU", "GELU", "SiLU", "Swish",
    "Softmax",
    "MSELoss", "CrossEntropyLoss", "BCELoss",
]
