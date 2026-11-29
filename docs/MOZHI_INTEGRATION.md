# mznn in Mozhi

mznn includes a pure-Mozhi implementation at `mz/mznn.mz`. This implementation does not require the C++ shared library.

## Install into the Mozhi library directory

The documented Mozhi library layout uses `MOZHI_LIB_DIR` (default: `~/.mozhi/libs`). Install the mznn module there:

```bash
bash scripts/install-mozhi.sh
# or use a custom library directory:
MOZHI_LIB_DIR=/path/to/libs bash scripts/install-mozhi.sh
```

The installer downloads the library from the repository's main branch and places it at `mznn/mznn.mz`.

## Run the XOR example

From the mznn repository after installing the library:

```bash
mozhi examples/xor.mz
```

The example imports `mznn`, creates a small Sequential network, trains it on XOR, and reports predictions and accuracy.

## Import API

```mozhi
import mznn from "mznn"

model = mznn.Sequential([mznn.Linear(2, 8), "tanh", mznn.Linear(8, 1)])
mznn.train(model, X, y, 2000, 0.02, "adam", "mse", 500)
pred = mznn.predict(model, X)
```

## Notes

- This is the pure-Mozhi implementation, not the C++ FFI binding.
- The installer does not modify the interpreter or register the package in a registry.
- It installs the current main-branch source; pin a release or commit for reproducible installations.
