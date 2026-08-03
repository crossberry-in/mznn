# mznn — backend selector.
# mznn can run on either the single C++ engine ("cpp", the default) or the
# real PyTorch library ("torch"). The public API (`nn`, `optim`, `loss`,
# `F`, `save`, `load`) is identical; only the computation backend differs.
_ENGINE = {"name": "cpp"}


def current():
    return _ENGINE["name"]


def use_cpp():
    """Select the single C++ engine backend (default)."""
    _ENGINE["name"] = "cpp"


def use_torch():
    """Select the real-PyTorch backend (requires `pip install torch`)."""
    try:
        import torch  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "mznn torch backend requires PyTorch: `pip install torch`") from e
    _ENGINE["name"] = "torch"


def available_backends():
    out = ["cpp"]
    try:
        import torch  # noqa: F401
        out.append("torch")
    except ImportError:
        pass
    return out
