/**
 * mznn.js — Mozhi Neural Network (JavaScript Implementation)
 * Feedforward MLP with backpropagation, no external deps
 * 
 * Usage: node javascript/mznn.js
 * From Mozhi: run("node javascript/mznn.js")
 */

// ============================================================
// Activation Functions
// ============================================================

function sigmoid(x) {
    if (x < -500) x = -500;
    if (x > 500) x = 500;
    return 1.0 / (1.0 + Math.exp(-x));
}

function sigmoidDeriv(x) {
    const s = sigmoid(x);
    return s * (1.0 - s);
}

function relu(x) {
    return x > 0 ? x : 0.0;
}

function reluDeriv(x) {
    return x > 0 ? 1.0 : 0.0;
}

function tanhFn(x) {
    return Math.tanh(x);
}

function tanhDeriv(x) {
    const t = Math.tanh(x);
    return 1.0 - t * t;
}

// ============================================================
// Neural Network
// ============================================================

class NeuralNetwork {
    constructor(layers, activation = 'sigmoid', lr = 0.01) {
        this.layers = layers;
        this.activation = activation;
        this.learningRate = lr;
        this.weights = [];
        this.biases = [];
        this.zValues = [];
        this.aValues = [];

        // Initialize weights with Xavier/He
        for (let i = 0; i < layers.length - 1; i++) {
            const limit = Math.sqrt(2.0 / layers[i]);
            const w = [];
            const b = [];
            for (let j = 0; j < layers[i]; j++) {
                const row = [];
                for (let k = 0; k < layers[i + 1]; k++) {
                    // Box-Muller for normal distribution
                    const u1 = Math.random();
                    const u2 = Math.random();
                    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
                    row.push(z * limit);
                }
                w.push(row);
            }
            for (let j = 0; j < layers[i + 1]; j++) {
                b.push(0.0);
            }
            this.weights.push(w);
            this.biases.push(b);
        }
    }

    activate(x) {
        switch (this.activation) {
            case 'sigmoid': return sigmoid(x);
            case 'relu': return relu(x);
            case 'tanh': return tanhFn(x);
            default: return sigmoid(x);
        }
    }

    activateDeriv(x) {
        switch (this.activation) {
            case 'sigmoid': return sigmoidDeriv(x);
            case 'relu': return reluDeriv(x);
            case 'tanh': return tanhDeriv(x);
            default: return sigmoidDeriv(x);
        }
    }

    // Forward pass
    forward(input) {
        this.zValues = [];
        this.aValues = [input.slice()];

        let a = input.slice();
        for (let i = 0; i < this.weights.length; i++) {
            const z = [];
            for (let j = 0; j < this.layers[i + 1]; j++) {
                let sum = this.biases[i][j];
                for (let k = 0; k < this.layers[i]; k++) {
                    sum += a[k] * this.weights[i][k][j];
                }
                z.push(sum);
            }
            this.zValues.push(z.slice());

            const newA = [];
            for (let j = 0; j < this.layers[i + 1]; j++) {
                newA.push(this.activate(z[j]));
            }
            a = newA;
            this.aValues.push(a.slice());
        }
        return a;
    }

    // Backward pass (single sample)
    backward(input, target) {
        const output = this.forward(input);
        const nLayers = this.weights.length;
        const deltas = [];

        // Output layer delta
        const outputDelta = [];
        for (let j = 0; j < output.length; j++) {
            const error = output[j] - target[j];
            outputDelta.push(error * this.activateDeriv(this.zValues[nLayers - 1][j]));
        }
        deltas[nLayers - 1] = outputDelta;

        // Hidden layers
        for (let i = nLayers - 2; i >= 0; i--) {
            const delta = [];
            for (let j = 0; j < this.layers[i + 1]; j++) {
                let error = 0.0;
                for (let k = 0; k < this.layers[i + 2]; k++) {
                    error += deltas[i + 1][k] * this.weights[i + 1][j][k];
                }
                delta.push(error * this.activateDeriv(this.zValues[i][j]));
            }
            deltas[i] = delta;
        }

        // Update weights and biases
        for (let i = 0; i < nLayers; i++) {
            for (let j = 0; j < this.layers[i + 1]; j++) {
                for (let k = 0; k < this.layers[i]; k++) {
                    this.weights[i][k][j] -= this.learningRate * deltas[i][j] * this.aValues[i][k];
                }
                this.biases[i][j] -= this.learningRate * deltas[i][j];
            }
        }
    }

    // Train on dataset
    train(X, y, epochs, verbose = true) {
        for (let epoch = 0; epoch < epochs; epoch++) {
            let totalLoss = 0.0;
            let correct = 0;

            // Shuffle
            const indices = Array.from({ length: X.length }, (_, i) => i);
            for (let i = indices.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1));
                [indices[i], indices[j]] = [indices[j], indices[i]];
            }

            for (const idx of indices) {
                this.backward(X[idx], y[idx]);
                const pred = this.forward(X[idx]);
                for (let j = 0; j < pred.length; j++) {
                    totalLoss += (pred[j] - y[idx][j]) ** 2;
                }
                if (pred.length === 1) {
                    const p = pred[0] >= 0.5 ? 1 : 0;
                    const t = y[idx][0] >= 0.5 ? 1 : 0;
                    if (p === t) correct++;
                }
            }

            totalLoss /= X.length;
            const acc = correct / X.length;

            if (verbose && (epoch % Math.max(1, Math.floor(epochs / 10)) === 0 || epoch === epochs - 1)) {
                console.log(`Epoch ${epoch}/${epochs} — loss: ${totalLoss.toFixed(6)} — acc: ${acc.toFixed(4)}`);
            }
        }
    }

    // Predict
    predict(input) {
        return this.forward(input);
    }

    // Summary
    summary() {
        let params = 0;
        for (let i = 0; i < this.weights.length; i++) {
            params += this.layers[i] * this.layers[i + 1] + this.layers[i + 1];
        }
        console.log('Neural Network:');
        console.log(`  Layers: [${this.layers.join(', ')}]`);
        console.log(`  Activation: ${this.activation}`);
        console.log(`  Learning rate: ${this.learningRate}`);
        console.log(`  Parameters: ${params}`);
    }
}

// ============================================================
// XOR Demo
// ============================================================

function runDemo() {
    console.log('=== mznn: XOR Demo (JavaScript) ===');

    const X = [[0, 0], [0, 1], [1, 0], [1, 1]];
    const y = [[0], [1], [1], [0]];

    const nn = new NeuralNetwork([2, 4, 1], 'tanh', 0.5);
    nn.summary();
    console.log('\nTraining...');
    nn.train(X, y, 2000, true);

    console.log('\nResults:');
    for (let i = 0; i < X.length; i++) {
        const pred = nn.predict(X[i]);
        console.log(`  [${X[i]}] -> ${pred[0].toFixed(4)} (expected ${y[i][0]})`);
    }
}

// Run
runDemo();
