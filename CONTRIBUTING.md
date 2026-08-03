# Contributing to mznn

## Keeping Language Implementations in Sync

mznn has implementations in Python, C++, JavaScript, and Julia. When adding a feature, **implement it in all languages** or clearly document which languages support it.

### Priority order for implementations:
1. **Python** — reference implementation (most features first)
2. **C++** — binary distribution (must compile and run standalone)
3. **JavaScript** — browser/Node.js compatible
4. **Julia** — scientific computing

### Feature parity checklist:
- [ ] Activation functions match
- [ ] Optimizer parameters match
- [ ] JSON model format is compatible (same keys)
- [ ] XOR demo produces correct results
- [ ] CLI flags are consistent

## Development

```bash
# Test Python
python3 python/mznn.py --demo

# Test C++
g++ -std=c++17 -O2 -s -o /tmp/mznn cpp/mznn.cpp -lm
/tmp/mznn --demo

# Test JavaScript
node javascript/mznn.js --demo

# Test from Mozhi
mozhi-interpreter examples/xor_demo.mz
```

## Release Process

1. Update version in all files
2. Update CHANGELOG.md
3. Tag: `git tag v2.x.0`
4. Push: `git push origin v2.x.0`
5. CI creates release with binaries
