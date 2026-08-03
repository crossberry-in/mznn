# mznn — low-level ctypes binding to the single C++ engine.
# This is the ONLY place in the Python package that touches the C API.
# Everything else (nn, optim, loss, ...) is a thin PyTorch-like wrapper
# built on top of the functions here.
import ctypes as C
import os
import numpy as np

_cdll = None


def _find_lib():
    """Locate libmznn.so. Prefer $MZNN_LIB, then known build locations."""
    env = os.environ.get("MZNN_LIB")
    candidates = []
    if env:
        candidates.append(env)
    here = os.path.dirname(os.path.abspath(__file__))
    # python/mznn/ -> ../../core/build/libmznn.so
    candidates.append(os.path.join(here, "..", "..", "core", "build", "libmznn.so"))
    candidates.append(os.path.join(here, "..", "..", "core", "build", "libmznn.dylib"))
    candidates.append(os.path.join(here, "..", "..", "core", "build", "mznn.dll"))
    candidates.append(os.path.join(here, "_libmznn.so"))
    for c in candidates:
        if os.path.exists(c):
            return c
    raise OSError(
        "mznn: could not find the compiled core (libmznn.so). Build it with:\n"
        "    cd core && make\n"
        "or set the MZNN_LIB environment variable to its path."
    )


def _load():
    global _cdll
    if _cdll is not None:
        return _cdll
    lib = C.CDLL(_find_lib())

    cdb = C.c_double

    # ---- model ----
    lib.mznn_model_new.restype = C.c_void_p
    lib.mznn_model_free.argtypes = [C.c_void_p]
    lib.mznn_model_add_linear.argtypes = [C.c_void_p, C.c_int, C.c_int]
    lib.mznn_model_add_activation.argtypes = [C.c_void_p, C.c_char_p]
    lib.mznn_model_add_dropout.argtypes = [C.c_void_p, cdb]
    lib.mznn_model_num_layers.restype = C.c_int
    lib.mznn_model_num_layers.argtypes = [C.c_void_p]
    lib.mznn_model_input_size.restype = C.c_int
    lib.mznn_model_input_size.argtypes = [C.c_void_p]
    lib.mznn_model_output_size.restype = C.c_int
    lib.mznn_model_output_size.argtypes = [C.c_void_p]
    lib.mznn_model_train.argtypes = [C.c_void_p]
    lib.mznn_model_eval.argtypes = [C.c_void_p]
    lib.mznn_model_is_training.restype = C.c_int
    lib.mznn_model_is_training.argtypes = [C.c_void_p]

    lib.mznn_model_forward.argtypes = [C.c_void_p, C.POINTER(cdb),
                                       C.c_int, C.c_int, C.POINTER(cdb)]
    lib.mznn_model_forward.restype = C.c_int
    lib.mznn_model_backward.argtypes = [C.c_void_p, C.POINTER(cdb),
                                        C.c_int, C.c_int]
    lib.mznn_model_backward.restype = C.c_int

    lib.mznn_model_num_params.restype = C.c_int
    lib.mznn_model_num_params.argtypes = [C.c_void_p]
    lib.mznn_model_get_params.argtypes = [C.c_void_p, C.POINTER(cdb)]
    lib.mznn_model_set_params.argtypes = [C.c_void_p, C.POINTER(cdb)]
    lib.mznn_model_num_grads.restype = C.c_int
    lib.mznn_model_num_grads.argtypes = [C.c_void_p]
    lib.mznn_model_get_grads.argtypes = [C.c_void_p, C.POINTER(cdb)]
    lib.mznn_model_zero_grad.argtypes = [C.c_void_p]

    lib.mznn_model_to_json.restype = C.c_char_p
    lib.mznn_model_to_json.argtypes = [C.c_void_p]
    lib.mznn_model_from_json.argtypes = [C.c_void_p, C.c_char_p]
    lib.mznn_free.argtypes = [C.c_void_p]

    # ---- loss ----
    lib.mznn_loss.argtypes = [C.c_char_p, C.POINTER(cdb), C.c_int, C.c_int,
                              C.POINTER(cdb), C.c_int, C.c_int,
                              C.POINTER(cdb), C.POINTER(cdb)]
    lib.mznn_loss.restype = C.c_int

    # ---- optimizers ----
    lib.mznn_optim_new.restype = C.c_void_p
    lib.mznn_optim_new.argtypes = [C.c_void_p, C.c_char_p, cdb, cdb, cdb, cdb,
                                   cdb, cdb]
    lib.mznn_optim_free.argtypes = [C.c_void_p]
    lib.mznn_optim_step.argtypes = [C.c_void_p]
    lib.mznn_optim_zero_grad.argtypes = [C.c_void_p]
    lib.mznn_optim_set_lr.argtypes = [C.c_void_p, cdb]
    lib.mznn_optim_lr.restype = cdb
    lib.mznn_optim_lr.argtypes = [C.c_void_p]

    lib.mznn_version.restype = C.c_char_p
    lib.mznn_last_error.restype = C.c_char_p

    _cdll = lib
    return lib


def lib():
    return _load()


def _c_double_ptr(a):
    """ctypes double* from a numpy float64 array (contiguous)."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    return a.ctypes.data_as(C.POINTER(C.c_double))


def version():
    return _load().mznn_version().decode()


def check(ret):
    """Raise a RuntimeError with the core's error message if ret < 0."""
    if ret < 0:
        raise RuntimeError(_load().mznn_last_error().decode())
