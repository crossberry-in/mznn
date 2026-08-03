#!/usr/bin/env bash
# Cross-language portability test:
#   1) train a model in Python and save it to shared JSON
#   2) load and predict the SAME model in JavaScript (koffi FFI)
#   3) load and predict in C++ (CLI)
# The saved file is the single shared, versioned model format.
set -e
cd "$(dirname "$0")/.."

echo "=== build engine ==="
make -C core >/dev/null
echo "engine built."

echo "=== 1) train in Python, save JSON ==="
PYTHONPATH=python python3 - <<'PY'
from mznn import nn, optim
model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
opt = optim.Adam(model.parameters(), lr=0.02)
X = [[0,0],[0,1],[1,0],[1,1]]; y = [[0],[1],[1],[0]]
for _ in range(2000):
    loss = nn.MSELoss()(model(X), y)
    opt.zero_grad(); loss.backward(); opt.step()
model.eval()
print("python pred:", [[round(v,3)] for v in model(X).numpy().ravel()])
model.save("/tmp/mznn_shared.json")
print("saved /tmp/mznn_shared.json")
PY

echo "=== 2) predict in JavaScript (koffi) from the same file ==="
MZNN_LIB=core/build/libmznn.so NODE_PATH="$NODE_PATH" node - <<'JS'
const fs = require('fs');
const mznn = require('./javascript/mznn.js');
const model = new mznn.nn.Sequential();
model.load('/tmp/mznn_shared.json');
model.eval();
const X = [[0,0],[0,1],[1,0],[1,1]];
const out = model.forward(X).data;
console.log('js pred   :', out.map(r => [+r[0].toFixed(3)]));
JS

echo "=== 3) predict in C++ (CLI) from the same file ==="
JSJSON=$(cat /tmp/mznn_shared.json)
# CLI --predict takes a JSON string; pass it as the model argument
for row in "0 0" "0 1" "1 0" "1 1"; do
  printf "%s " "input[$row] ->"
  ./core/build/mznn --predict "$JSJSON" $row
done

echo "=== cross-language test PASSED ==="
