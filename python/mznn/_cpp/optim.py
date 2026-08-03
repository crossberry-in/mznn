# mznn — Optimizers (torch.optim analog)
# Optimizers live outside the model. They are constructed over a model's
# parameters and step by delegating to the engine's optimizer, which owns all
# internal state (moments, velocity, timestep). The Python class is a thin
# PyTorch-like facade.
from .. import _lib


class Optimizer:
    _name = "sgd"

    def __init__(self, params, lr=0.01, momentum=0.0,
                 beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        if lr < 0:
            raise ValueError("learning rate must be >= 0")
        self.param_groups = [{"params": list(params), "lr": lr}]
        self.defaults = {"lr": lr}
        self._model = None
        self._c = None
        # all params should share one model; take the first
        params = self.param_groups[0]["params"]
        if params:
            self._model = params[0]._model
            lib = _lib.lib()
            self._c = lib.mznn_optim_new(
                self._model._ensure_c(), self._name.encode(),
                float(lr), float(momentum), float(beta1), float(beta2),
                float(eps), float(weight_decay))
            if not self._c:
                raise RuntimeError("failed to create optimizer: "
                                   + _lib.lib().mznn_last_error().decode())

    def step(self):
        if self._c is not None:
            _lib.lib().mznn_optim_step(self._c)

    def zero_grad(self, set_to_none=False):
        if self._c is not None:
            _lib.lib().mznn_optim_zero_grad(self._c)

    def _set_lr(self, lr):
        if self._c is not None:
            _lib.lib().mznn_optim_set_lr(self._c, float(lr))
        self.defaults["lr"] = lr
        self.param_groups[0]["lr"] = lr


class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        # pick engine optimizer by whether momentum is requested
        self._name = "sgd_momentum" if momentum > 0 else "sgd"
        super().__init__(params, lr=lr, momentum=momentum,
                         weight_decay=weight_decay)


class Adam(Optimizer):
    _name = "adam"

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0):
        super().__init__(params, lr=lr, beta1=betas[0], beta2=betas[1],
                         eps=eps, weight_decay=weight_decay)


class AdamW(Optimizer):
    _name = "adamw"

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=1e-2):
        super().__init__(params, lr=lr, beta1=betas[0], beta2=betas[1],
                         eps=eps, weight_decay=weight_decay)
