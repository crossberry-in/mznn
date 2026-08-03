# mznn Architecture

This document explains how mznn is built and why it stays a single engine
across many languages.

## The core idea

A neural network is a small, fixed set of math: matrix multiply, an activation,
a loss, and gradient descent. mznn implements **that** once, in C++, and every
other language merely forwards calls to it. This has two big wins:

- **Consistency** — the model you train in Python is numerically identical to
  the one you load in JavaScript or Julia.
- **Learnability** — there is exactly one place to read to understand how it
  works.

## The C++ core (`core/`)

### `Tensor` — `tensor.hpp`

A simple row-major 2D matrix (`rows × cols`) stored in a `std::vector<double>`.
It provides the matrix primitives the whole library needs:

- `matmul`, `transposed`, elementwise `apply`
- shape/access helpers
- an optional `grad` buffer — when a `Tensor` is used as a `Parameter`, it
  holds both a value and the accumulated gradient, just like PyTorch.

```cpp
Tensor x(4, 2);          // batch=4, features=2
Tensor w(8, 2);          // linear weight [out, in]
Tensor out = x.matmul(w.transposed());  // (4 x 2) * (2 x 8) -> (4 x 8)
```

### `Module` — `module.hpp`

The foundation mirrors `nn.Module`:

```cpp
class Module {
    virtual Tensor forward (const Tensor& input) = 0;          // y = f(x)
    virtual Tensor backward(const Tensor& upstream_grad) = 0;  // dL/dx, fills grads
    void train(); void eval();                                  // propagates to children
    std::vector<Parameter> parameters();                        // named, shared tensors
};
```

A `Parameter` holds a `std::shared_ptr<Tensor>`, so the module, the optimizer
and the serializer all observe and mutate the **same** underlying tensor — no
stale copies.

### How backprop works (manual, by design)

`backward(upstream)` implements the chain rule directly, layer by layer. For a
`Linear` layer `y = x W^T + b` with upstream gradient `dL/dy`:

```
dL/dW = dL/dy^T · x        (out x in)      <- accumulated into W.grad
dL/db = sum over batch dL/dy               <- accumulated into b.grad
dL/dx = dL/dy · W          (batch x in)    <- passed to the previous layer
```

Activations store their pre-activation and apply `f'(·)` elementwise. A
`Sequential` runs layers forward in order and backward in reverse, threading the
gradient back to the input.

### Losses — `loss.hpp`

A loss returns both the scalar value *and* `dL/d(output)`, which is exactly the
"upstream gradient" the model needs:

```cpp
LossResult r = loss_forward(LossKind::MSE, output, target);
model.backward(r.grad);   // == loss.backward() in PyTorch
```

CrossEntropy is implemented with a numerically stable softmax and the
`softmax - one_hot` gradient.

### Optimizers — `optim.hpp`

Optimizers are **separate from the model**, exactly like `torch.optim`. They
take the model's parameters, own their state (Adam's `m`/`v`, SGD's velocity,
the timestep), and on `step()` mutate the shared parameter tensors using the
gradients `backward()` wrote.

### Serialization — `serialize.hpp`

Models round-trip through a plain, **versioned JSON** format — no binary blob,
so any language can parse it:

```json
{ "format": "mznn", "version": 2,
  "layers": [
    { "type": "linear", "in": 2, "out": 8, "weight": [...], "bias": [...] },
    { "type": "activation", "kind": "tanh" },
    { "type": "linear", "in": 8, "out": 1, "weight": [...], "bias": [...] }
  ] }
```

The header includes a tiny self-contained JSON parser so the core has zero
external dependencies.

### The C API — `c_api.h` / `c_api.cpp`

The single binding boundary. It exposes opaque handles (`mznn_model`,
`mznn_optimizer`) and small functions that take/return only C types (`double*`,
`int`, `const char*`), so any language with an FFI can drive the engine. Python
uses `ctypes`, JavaScript uses `koffi`, Julia uses `ccall` — all against the
same headers.

### CLI + `--serve` — `tools/mznn_cli.cpp`

Besides `--demo/--train/--predict`, `mznn --serve` speaks a line-delimited JSON
protocol over stdio. Languages without a convenient native FFI (Mozhi) talk to
the engine through this bridge — still the *same* C++ engine, still thin
wrappers.

## The bindings

| Binding | Mechanism | File |
|---------|-----------|------|
| Python  | `ctypes` on `libmznn.so` | `python/mznn/_lib.py` (only FFI file) + PyTorch-like wrappers |
| JS      | `koffi` FFI | `javascript/mznn.js` |
| Julia   | `ccall` FFI | `julia/mznn.jl` |
| Mozhi   | CLI / `--serve` | `mz/mznn.mz` |

Each binding exposes the same PyTorch-shaped surface (`Sequential`, `Linear`,
`MSELoss`, `Adam`, `forward`, `backward`, `step`, `train/eval`, `save/load`),
so moving between languages is trivial.

## Why this stays fast enough and simple

- CPU-only, no GPU/CUDA.
- Single dense loop in `Tensor::matmul` — readable and fine for educational
  MLPs.
- No autograd tape: gradients are computed by hand-written, layer-local rules.
  This is *deliberately* simpler than PyTorch's full graph while keeping the
  same user-facing API.
