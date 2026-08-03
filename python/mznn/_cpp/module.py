# mznn — Module system (torch.nn analog)
# Build networks by composing layers the PyTorch way. Each Python layer is a
# thin descriptor; the actual computation is performed by the shared C++
# engine, which is built once from these descriptors.
import numpy as np
from .. import _lib
from .tensor import Tensor


# ---------------------------------------------------------------------------
# Parameter: a view into one slice of the engine's flat parameter vector.
# ---------------------------------------------------------------------------
class Parameter:
    def __init__(self, model, index, shape):
        self._model = model     # the Sequential (owns the C model)
        self._index = index     # start offset in the flat vector
        self._shape = shape

    @property
    def shape(self):
        return tuple(self._shape)

    @property
    def data(self):
        """Read the parameter values from the engine."""
        return self._model._get_param_slice(self._index, int(np.prod(self._shape)))

    @data.setter
    def data(self, value):
        v = np.asarray(value, dtype=np.float64).reshape(-1)
        if v.size != int(np.prod(self._shape)):
            raise ValueError("data assignment size mismatch")
        self._model._set_param_slice(self._index, v)

    @property
    def grad(self):
        """Current gradient (from the last backward()), shape = parameter shape."""
        g = self._model._get_grad_slice(self._index, int(np.prod(self._shape)))
        return g.reshape(self._shape)

    def numpy(self):
        return self.data

    def __repr__(self):
        return f"Parameter(shape={tuple(self._shape)}, requires_grad=True)"


# ---------------------------------------------------------------------------
# Module base
# ---------------------------------------------------------------------------
class Module:
    def __init__(self):
        self.training = True

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def train(self):
        self.training = True
        return self

    def eval(self):
        self.training = False
        return self

    def parameters(self):
        raise NotImplementedError

    def zero_grad(self):
        for p in self.parameters():
            pass  # grads are reset via the engine on the Sequential path


# ---------------------------------------------------------------------------
# Linear
# ---------------------------------------------------------------------------
class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self._spec = ("linear", in_features, out_features)

    def forward(self, x):
        raise NotImplementedError(
            "Call a model (nn.Sequential) that contains this layer.")

    def __repr__(self):
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}, bias={self.has_bias})"


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------
class _Activation(Module):
    _name = "relu"

    def __repr__(self):
        return f"{type(self).__name__}()"


class ReLU(_Activation):
    _name = "relu"
class LeakyReLU(_Activation):
    _name = "leaky_relu"
class Tanh(_Activation):
    _name = "tanh"
class Sigmoid(_Activation):
    _name = "sigmoid"
class ELU(_Activation):
    _name = "elu"
class GELU(_Activation):
    _name = "gelu"
class SiLU(_Activation):
    _name = "silu"
class Swish(_Activation):
    _name = "silu"
class Softmax(_Activation):
    _name = "softmax"


# ---------------------------------------------------------------------------
# Dropout
# ---------------------------------------------------------------------------
class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def __repr__(self):
        return f"Dropout(p={self.p})"


_ACTIVATION_TYPES = {
    "relu": ReLU, "leaky_relu": LeakyReLU, "tanh": Tanh, "sigmoid": Sigmoid,
    "elu": ELU, "gelu": GELU, "silu": SiLU, "swish": Swish, "softmax": Softmax,
}


def _layers_from_json(json_str):
    """Reconstruct layer descriptors from the engine's JSON format."""
    import json as _json
    root = _json.loads(json_str)
    layers = []
    for spec in root["layers"]:
        t = spec["type"]
        if t == "linear":
            layers.append(Linear(spec["in"], spec["out"]))
        elif t == "activation":
            layers.append(_ACTIVATION_TYPES[spec["kind"]]())
        else:
            raise TypeError(f"mznn: unknown layer type {t!r}")
    return layers


# ---------------------------------------------------------------------------
# Sequential
# ---------------------------------------------------------------------------
class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        self._layers = list(layers)
        self._c = None  # C engine handle, built lazily

    # ---- layer management --------------------------------------------------
    def add(self, layer):
        self._layers.append(layer)
        self._c = None
        return self

    def __len__(self):
        return len(self._layers)

    def __getitem__(self, i):
        return self._layers[i]

    def __repr__(self):
        s = "Sequential(\n"
        for i, l in enumerate(self._layers):
            s += f"  ({i}): {l!r}\n"
        s += ")"
        return s

    # ---- engine build ------------------------------------------------------
    def _build(self):
        lib = _lib.lib()
        m = lib.mznn_model_new()
        try:
            for layer in self._layers:
                if isinstance(layer, Linear):
                    lib.mznn_model_add_linear(m, layer.in_features, layer.out_features)
                elif isinstance(layer, _Activation):
                    lib.mznn_model_add_activation(m, layer._name.encode())
                elif isinstance(layer, Dropout):
                    lib.mznn_model_add_dropout(m, float(layer.p))
                else:
                    raise TypeError(f"mznn: unsupported layer {layer!r}")
        except Exception:
            lib.mznn_model_free(m)
            raise
        self._c = m
        # default to training mode
        lib.mznn_model_train(m)

    def _ensure_c(self):
        if self._c is None:
            self._build()
        return self._c

    # ---- mode --------------------------------------------------------------
    def train(self):
        self.training = True
        if self._c is not None:
            _lib.lib().mznn_model_train(self._c)
        return self

    def eval(self):
        self.training = False
        if self._c is not None:
            _lib.lib().mznn_model_eval(self._c)
        return self

    # ---- forward -----------------------------------------------------------
    def forward(self, x):
        lib = _lib.lib()
        m = self._ensure_c()
        x = x if isinstance(x, Tensor) else Tensor(x)
        a = np.ascontiguousarray(x.data, dtype=np.float64)
        batch, in_cols = a.shape
        out_cols = lib.mznn_model_output_size(m)
        out = np.zeros((batch, out_cols), dtype=np.float64)
        rc = lib.mznn_model_forward(
            m, _lib._c_double_ptr(a), batch, in_cols,
            _lib._c_double_ptr(out))
        _lib.check(rc)
        return Tensor(out, model=self)

    def _backward(self, grad):
        """Propagate the loss gradient through the engine (called by loss.backward)."""
        lib = _lib.lib()
        m = self._ensure_c()
        g = np.ascontiguousarray(np.asarray(grad, dtype=np.float64))
        batch, out_cols = g.shape
        rc = lib.mznn_model_backward(m, _lib._c_double_ptr(g), batch, out_cols)
        _lib.check(rc)

    # ---- parameters --------------------------------------------------------
    def parameters(self):
        lib = _lib.lib()
        m = self._ensure_c()
        n = lib.mznn_model_num_params(m)
        names = []
        # parameter order matches the engine's flat layout
        count = lib.mznn_model_num_params(m)
        shapes = self._param_shapes()
        params, idx = [], 0
        for shape in shapes:
            size = int(np.prod(shape))
            params.append(Parameter(self, idx, shape))
            idx += size
        return params

    def _param_shapes(self):
        lib = _lib.lib()
        m = self._ensure_c()
        shapes = []
        for layer in self._layers:
            if isinstance(layer, Linear):
                shapes.append((layer.out_features, layer.in_features))  # weight
                if layer.has_bias:
                    shapes.append((layer.out_features, 1))              # bias
        return shapes

    # flat access used by Parameter
    def _get_param_slice(self, index, size):
        lib = _lib.lib()
        m = self._ensure_c()
        buf = np.zeros(lib.mznn_model_num_params(m), dtype=np.float64)
        lib.mznn_model_get_params(m, _lib._c_double_ptr(buf))
        return buf[index:index + size].copy()

    def _set_param_slice(self, index, value):
        lib = _lib.lib()
        m = self._ensure_c()
        buf = np.zeros(lib.mznn_model_num_params(m), dtype=np.float64)
        lib.mznn_model_get_params(m, _lib._c_double_ptr(buf))
        buf[index:index + value.size] = value
        lib.mznn_model_set_params(m, _lib._c_double_ptr(buf))

    def _get_grad_slice(self, index, size):
        lib = _lib.lib()
        m = self._ensure_c()
        buf = np.zeros(lib.mznn_model_num_grads(m), dtype=np.float64)
        lib.mznn_model_get_grads(m, _lib._c_double_ptr(buf))
        return buf[index:index + size].copy()

    def zero_grad(self):
        if self._c is not None:
            _lib.lib().mznn_model_zero_grad(self._c)

    # ---- serialization -----------------------------------------------------
    def to_json(self):
        lib = _lib.lib()
        m = self._ensure_c()
        s = lib.mznn_model_to_json(m)
        return s.decode()

    def state_dict(self):
        """Return {name: numpy array} in parameter order (PyTorch-like)."""
        params = self.parameters()
        names, idx = [], 0
        for layer in self._layers:
            if isinstance(layer, Linear):
                names.append(f"{idx}.weight"); idx += 1
                if layer.has_bias:
                    names.append(f"{idx}.bias"); idx += 1
        sd = {}
        for name, p in zip(names, params):
            sd[name] = p.data.copy().reshape(p.shape)
        return sd

    def load_state_dict(self, state_dict):
        params = self.parameters()
        names = list(state_dict.keys())
        for name, p in zip(names, params):
            v = np.asarray(state_dict[name], dtype=np.float64).reshape(-1)
            if v.size != int(np.prod(p.shape)):
                raise ValueError(f"size mismatch for {name}: "
                                 f"{v.size} vs {p.shape}")
            p.data = v
        return self

    def save(self, path):
        with open(path, "w") as f:
            f.write(self.to_json())

    def load(self, path):
        with open(path) as f:
            self.from_json(f.read())
        return self

    def from_json(self, json_str):
        lib = _lib.lib()
        m = lib.mznn_model_new()
        rc = lib.mznn_model_from_json(m, json_str.encode())
        _lib.check(rc)
        if self._c is not None:
            lib.mznn_model_free(self._c)
        self._c = m
        # refresh layer descriptors from JSON so Python stays in sync
        self._layers = _layers_from_json(json_str)
        return self
