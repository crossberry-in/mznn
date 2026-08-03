# mznn in Mozhi

mznn is implemented in **Mozhi** as a first-class, pure-Mozhi library
(`mz/mznn.mz`), following the documented Mozhi language specification
(crossberry-in/mozhi-doc). All `.mz` examples under `examples/` use it.

> For any question about the Mozhi language itself, see the **mozhi-doc**
> repository (specification, language reference, quick start) and the
> **mozhi** repository.

## Why a pure-Mozhi implementation

Alongside the C++-engine bindings, mznn ships a self-contained Mozhi version
with **no external dependency**: the network math (matrix ops, activations,
losses, optimizers) is written directly in Mozhi. This makes the library
portable to any conforming Mozhi runtime and doubles as a readable, educational
reference implementation of a neural network.

## API

```mozhi
import mznn from "mznn"

# Build a network: 2 -> 8 (tanh) -> 1
model = mznn.Sequential([mznn.Linear(2, 8), "tanh", mznn.Linear(8, 1)])

# Train (full-batch, numerical gradients) with Adam + MSE
mznn.train(model, X, y, 2000, 0.02, "adam", "mse", 500)

# Predict
pred = mznn.predict(model, X)

# Losses and accuracy
mse = mznn.mse_loss(pred, y)
acc = mznn.accuracy(model, X, y)

# Save / load (portable JSON, format v3)
mznn.save(model, "/tmp/model.json")
loaded = mznn.load("/tmp/model.json")
```

### Activations

| Function | Notes |
|----------|-------|
| `mznn.sigmoid(x)` | `1/(1+e^-x)` |
| `mznn.tanh(x)` | `(e^2x-1)/(e^2x+1)` |
| `mznn.relu(x)` | `max(0,x)` |
| `mznn.leaky_relu(x)` | slope 0.01 |
| `mznn.elu(x)` | |
| `mznn.gelu(x)` | tanh approximation |
| `mznn.silu(x)` / `mznn.swish(x)` | `x*sigmoid(x)` |
| `mznn.softmax(v)` | over a vector |

Activation names in `Sequential` specs: `"sigmoid"`, `"tanh"`, `"relu"`,
`"leaky_relu"`, `"elu"`, `"gelu"`, `"silu"`, `"swish"`, `"softmax"`.

### Losses
- `mznn.mse_loss(pred, target)` — mean squared error
- `mznn.cross_entropy(pred, target)` — over softmax probabilities, class indices
- `mznn.binary_cross_entropy(pred, target)`

### Optimizers (passed as a name to `train`)
- `"sgd"`, `"sgd_momentum"` (momentum 0.9), `"adam"`, `"adamw"`

### Training
`train(model, X, y, epochs, lr, optim, loss, verbose)` performs full-batch
gradient descent using **numerical central-difference gradients** — simple,
exact, and easy to audit (see `mznn.gradient`). `verbose` prints loss every
`verbose` epochs (0 disables).

## Examples (all `.mz`, all use mznn)

| File | Shows |
|------|-------|
| `examples/xor.mz` | XOR training (2->8->1, tanh, Adam, MSE) |
| `examples/multiclass.mz` | 3-class classification (softmax + cross-entropy) |
| `examples/regression.mz` | fit `sin(x)` (GELU MLP + AdamW) |
| `examples/save_load.mz` | train → save → load → predict |
| `examples/gradient_check.mz` | numerical gradient inspection |
| `examples/xor_forward_demo.mz` | **runnable on the current interpreter** (core-language subset) |

## Running

A conforming Mozhi runtime (per mozhi-doc) can run the full library:

```bash
mozhi examples/xor.mz
mozhi examples/multiclass.mz
```

The bundled early interpreter in `mozhi-doc` is a minimal build (no structs,
no `push` inside functions, no array element mutation, limited math builtins),
so `examples/xor_forward_demo.mz` demonstrates the identical forward math using
only that core subset and **runs today**:

```bash
mozhi examples/xor_forward_demo.mz
```

## Package

The registry package (`pkg/mznn/`) bundles the library as `import mod from "mznn"`
with a `package.toml` manifest and package-level example + tests.
