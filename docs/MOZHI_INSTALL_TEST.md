# Mozhi integration smoke test

Run from the repository root:

```bash
bash scripts/install-mozhi.sh
mozhi examples/xor.mz
```

Expected behavior: the program reports the mznn version, trains the XOR model, prints predictions, and reports accuracy. Training results may vary because the implementation uses its own initialization and optimizer behavior.

This smoke test requires the Mozhi CLI to be installed. It has not been executed by this repository installer script.
