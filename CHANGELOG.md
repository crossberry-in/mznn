# Changelog

## v2.0.0 — 2026-08-03

### Added
- 8 activation functions: sigmoid, tanh, relu, leaky_relu, elu, gelu, swish, softmax
- 4 optimizers: SGD, Momentum, Adam, AdamW (decoupled weight decay)
- Weight initialization: Xavier/Glorot, He/Kaiming, orthogonal, normal, auto
- L2 weight decay regularization
- Dropout (inverted) with train/eval mode handling
- Mini-batch training with shuffling
- Loss functions: MSE, cross-entropy, categorical cross-entropy
- Gradient checking (numerical vs analytical)
- Versioned JSON model format (format_version = 2)
- Auto-download binary from GitHub release in .mz wrapper
- CLI: --demo, --train, --predict, --info, --version, --emit-python, --emit-js

### Changed
- Default optimizer changed from SGD to Adam
- Default activation changed from sigmoid to tanh
- Default network architecture: [2, 8, 1] (was [2, 4, 1])
- Model JSON now includes format_version, library, library_version
- Weight initialization auto-selects based on activation function

### Fixed
- Numerical stability in softmax (max subtraction)
- Gradient clipping in sigmoid to prevent overflow

## v1.1.0 — 2026-08-02

### Added
- Binary distribution (no source code in release)
- Embedded Python + JS scripts in C++ binary
- Auto-download from GitHub release in .mz wrapper
- Platform detection (Linux x86_64/ARM64, macOS, Windows)

## v1.0.0 — 2026-08-02

### Added
- Initial release
- Python implementation (numpy)
- C++ implementation (no dependencies)
- JavaScript implementation (Node.js)
- Julia implementation
- Mozhi wrapper (.mz)
- XOR demo in all languages
- Train, predict, save/load
- PKG manager support
