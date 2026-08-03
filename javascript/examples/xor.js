// mznn JS — train XOR with a PyTorch-like API (computation runs in the C++ core).
const mznn = require('../mznn.js');
const nn = mznn.nn;
const optim = mznn.optim;

const X = [[0, 0], [0, 1], [1, 0], [1, 1]];
const y = [[0], [1], [1], [0]];

const model = new nn.Sequential(
    new nn.Linear(2, 8),
    new nn.Tanh(),
    new nn.Linear(8, 1),
);
const criterion = new nn.MSELoss();
const optimizer = new optim.Adam(model.parameters(), { lr: 0.02 });

model.train();
for (let epoch = 0; epoch < 2000; epoch++) {
    const pred = model.forward(X);
    const loss = criterion(pred, y);
    optimizer.zeroGrad();
    loss.backward();
    optimizer.step();
    if ((epoch + 1) % 500 === 0) console.log(`epoch ${epoch + 1} loss=${loss.item().toFixed(6)}`);
}

model.eval();
const pred = model.forward(X);
let correct = 0;
for (let i = 0; i < 4; i++) {
    const p = pred.data[i][0];
    if ((p > 0.5 ? 1 : 0) === y[i][0]) correct++;
    console.log(`XOR(${X[i]}) -> ${p.toFixed(3)}  (expected ${y[i][0]})`);
}
console.log(`accuracy: ${correct}/4`);
