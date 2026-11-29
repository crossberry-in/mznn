# Build and run mznn

This repository contains a pure-Mozhi package at `pkg/mznn` and a C++ engine shared by language bindings.

## Build C++ engine

From the repository root:

```bash
chmod +x build.sh
./build.sh
```

This builds `core/build/mznn` and `core/build/libmznn.so`.

## CLI

```bash
./core/build/mznn --version
./core/build/mznn --info
./core/build/mznn --demo
```

## Tests

```bash
make -C core test
PYTHONPATH=python python tests/test_python.py
```

## Mozhi package

The Mozhi package is located in `pkg/mznn`. Its package metadata is `package.toml`; this project-level `pkg.yml` is a build/run reference, not a replacement for Mozhi package-manager metadata.

Examples:

```bash
mozhi examples/xor.mz
mozhi examples/multiclass.mz
```

## Notes

- Install a C++17 compiler and GNU Make.
- The root build script builds only the C++ engine.
- Language-specific dependencies are installed separately.
