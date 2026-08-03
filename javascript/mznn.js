/**
 * mznn — Mozhi Neural Network v2.0.0 (JavaScript)
 * 
 * MLP with: 7 activations, Adam optimizer, mini-batch, L2, dropout.
 * 
 * Usage: node javascript/mznn.js --demo
 * From Mozhi: run("node javascript/mznn.js --demo")
 */

const MZNN_VERSION = '2.0.0';
const MODEL_FORMAT_VERSION = 2;

// ============================================================
// Activations
// ============================================================

const Activations = {
    sigmoid: (z) => 1.0 / (1.0 + Math.exp(-Math.max(-500, Math.min(500, z)))),
    sigmoid_d: (z) => { const s = Activations.sigmoid(z); return s * (1 - s); },
    tanh: (z) => Math.tanh(z),
    tanh_d: (z) => 1 - Math.tanh(z) ** 2,
    relu: (z) => Math.max(0, z),
    relu_d: (z) => z > 0 ? 1 : 0,
    leaky_relu: (z, a=0.01) => z > 0 ? z : a * z,
    leaky_relu_d: (z, a=0.01) => z > 0 ? 1 : a,
    elu: (z, a=1.0) => z > 0 ? z : a * (Math.exp(Math.max(-500, z)) - 1),
    elu_d: (z, a=1.0) => z > 0 ? 1 : Activations.elu(z, a) + a,
    gelu: (z) => { const c = Math.sqrt(2/Math.PI); return 0.5*z*(1+Math.tanh(c*(z+0.044715*z**3))); },
    gelu_d: (z) => { const c=Math.sqrt(2/Math.PI); const i=c*(z+0.044715*z**3); const t=Math.tanh(i); return 0.5*(1+t)+0.5*z*(1-t*t)*c*(1+0.134145*z**2); },
    swish: (z) => z * Activations.sigmoid(z),
    swish_d: (z) => { const s=Activations.sigmoid(z); return s+z*s*(1-s); },
    get(name) {
        const r = { sigmoid:[this.sigmoid,this.sigmoid_d], tanh:[this.tanh,this.tanh_d],
            relu:[this.relu,this.relu_d], leaky_relu:[this.leaky_relu,this.leaky_relu_d],
            elu:[this.elu,this.elu_d], gelu:[this.gelu,this.gelu_d], swish:[this.swish,this.swish_d] };
        return r[name] || r.sigmoid;
    },
    available() { return Object.keys({sigmoid:1,tanh:1,relu:1,leaky_relu:1,elu:1,gelu:1,swish:1}); }
};

// ============================================================
// Neural Network
// ============================================================

class NeuralNetwork {
    constructor(layers, opts = {}) {
        this.layers = layers;
        this.activation = opts.activation || 'tanh';
        this.loss = opts.loss || 'mse';
        this.optimizer = opts.optimizer || 'adam';
        this.lr = opts.lr || 0.01;
        this.l2 = opts.l2 || 0.0;
        this.dropout = opts.dropout || 0.0;
        this.training = false;
        this.history = [];
        
        // Auto output activation
        if (opts.output_activation) this.output_activation = opts.output_activation;
        else if (this.loss === 'cross_entropy') this.output_activation = 'sigmoid';
        else this.output_activation = this.activation;
        
        [this.actFn, this.actD] = Activations.get(this.activation);
        [this.outActFn, this.outActD] = this.output_activation === 'softmax' 
            ? [null, null] : Activations.get(this.output_activation);
        
        // Init weights (He for relu-family, Xavier otherwise)
        this.weights = []; this.biases = [];
        const reluFamily = ['relu','leaky_relu','elu','gelu','swish'];
        for (let i = 0; i < layers.length - 1; i++) {
            const std = reluFamily.includes(this.activation) 
                ? Math.sqrt(2/layers[i]) : Math.sqrt(2/(layers[i]+layers[i+1]));
            const w = [], b = [];
            for (let j = 0; j < layers[i]; j++) {
                const row = [];
                for (let k = 0; k < layers[i+1]; k++) {
                    // Box-Muller
                    const u1 = Math.random() || 1e-10, u2 = Math.random();
                    row.push(Math.sqrt(-2*Math.log(u1)) * Math.cos(2*Math.PI*u2) * std);
                }
                w.push(row);
            }
            for (let j = 0; j < layers[i+1]; j++) b.push(0);
            this.weights.push(w); this.biases.push(b);
        }
        
        // Adam state
        this.adamT = 0;
        this.adamM = this.weights.map(w => w.map(r => r.map(() => 0)));
        this.adamV = this.weights.map(w => w.map(r => r.map(() => 0)));
    }
    
    forward(input) {
        this.zs = []; this.as_ = [input.slice()];
        let a = input.slice();
        for (let i = 0; i < this.weights.length; i++) {
            const z = [];
            for (let j = 0; j < this.layers[i+1]; j++) {
                let s = this.biases[i][j];
                for (let k = 0; k < this.layers[i]; k++) s += a[k] * this.weights[i][k][j];
                z.push(s);
            }
            this.zs.push(z.slice());
            const newA = [];
            for (let j = 0; j < this.layers[i+1]; j++) {
                if (i === this.weights.length - 1) {
                    newA.push(this.output_activation === 'sigmoid' 
                        ? Activations.sigmoid(z[j]) : this.outActFn ? this.outActFn(z[j]) : Activations.sigmoid(z[j]));
                } else {
                    newA.push(this.actFn(z[j]));
                    if (this.training && this.dropout > 0 && Math.random() < this.dropout) newA[j] = 0;
                    else if (this.training && this.dropout > 0) newA[j] /= (1 - this.dropout);
                }
            }
            a = newA; this.as_.push(a.slice());
        }
        return a;
    }
    
    backward(input, target) {
        const out = this.forward(input);
        const n = this.weights.length;
        const deltas = [];
        
        // Output delta
        const od = [];
        for (let j = 0; j < out.length; j++) {
            const err = out[j] - target[j];
            if (this.loss === 'cross_entropy') od.push(err);
            else od.push(err * (this.outActD ? this.outActD(this.zs[n-1][j]) : 1));
        }
        deltas[n-1] = od;
        
        // Hidden deltas
        for (let i = n-2; i >= 0; i--) {
            const d = [];
            for (let j = 0; j < this.layers[i+1]; j++) {
                let e = 0;
                for (let k = 0; k < this.layers[i+2]; k++) e += deltas[i+1][k] * this.weights[i+1][j][k];
                d.push(e * this.actD(this.zs[i][j]));
            }
            deltas[i] = d;
        }
        
        // Update with optimizer
        this.adamT++;
        const b1 = 0.9, b2 = 0.999, eps = 1e-8;
        for (let i = 0; i < n; i++)
            for (let j = 0; j < this.layers[i+1]; j++)
                for (let k = 0; k < this.layers[i]; k++) {
                    let g = deltas[i][j] * this.as_[i][k] + this.l2 * this.weights[i][k][j];
                    if (this.optimizer === 'adam' || this.optimizer === 'adamw') {
                        this.adamM[i][k][j] = b1 * this.adamM[i][k][j] + (1-b1) * g;
                        this.adamV[i][k][j] = b2 * this.adamV[i][k][j] + (1-b2) * g*g;
                        const mh = this.adamM[i][k][j] / (1 - Math.pow(b1, this.adamT));
                        const vh = this.adamV[i][k][j] / (1 - Math.pow(b2, this.adamT));
                        this.weights[i][k][j] -= this.lr * mh / (Math.sqrt(vh) + eps);
                    } else {
                        this.weights[i][k][j] -= this.lr * g;
                    }
                }
        for (let i = 0; i < n; i++)
            for (let j = 0; j < this.layers[i+1]; j++)
                this.biases[i][j] -= this.lr * deltas[i][j];
    }
    
    train(X, y, epochs, batchSize, verbose = true) {
        if (!batchSize) batchSize = X.length;
        for (let ep = 0; ep < epochs; ep++) {
            this.training = true;
            const idx = [...Array(X.length).keys()].sort(() => Math.random() - 0.5);
            for (let i = 0; i < X.length; i += batchSize) {
                for (let j = i; j < Math.min(i+batchSize, X.length); j++) {
                    this.backward(X[idx[j]], y[idx[j]]);
                }
            }
            this.training = false;
            let loss = 0, correct = 0;
            for (let i = 0; i < X.length; i++) {
                const p = this.forward(X[i]);
                for (let j = 0; j < p.length; j++) loss += (p[j]-y[i][j])**2;
                if (p.length === 1 && (p[0]>=0.5?1:0) === (y[i][0]>=0.5?1:0)) correct++;
            }
            loss /= X.length;
            this.history.push(loss);
            if (verbose && (ep % Math.max(1, Math.floor(epochs/10)) === 0 || ep === epochs-1))
                console.log(`Epoch ${ep}/${epochs} — loss: ${loss.toFixed(6)} — acc: ${(correct/X.length).toFixed(4)}`);
        }
    }
    
    predict(input) { this.training = false; return this.forward(input); }
    
    summary() {
        let params = 0;
        for (let i = 0; i < this.weights.length; i++) params += this.layers[i]*this.layers[i+1]+this.layers[i+1];
        console.log(`mznn v${MZNN_VERSION} — Layers: [${this.layers}] — Activation: ${this.activation} — Optimizer: ${this.optimizer} — Params: ${params}`);
    }
}

// ============================================================
// XOR Demo
// ============================================================

function runDemo() {
    console.log(`=== mznn XOR Demo (JavaScript v${MZNN_VERSION}) ===\n`);
    const X = [[0,0],[0,1],[1,0],[1,1]], y = [[0],[1],[1],[0]];
    const nn = new NeuralNetwork([2,8,1], {activation:'tanh', optimizer:'adam', lr:0.01});
    nn.summary();
    console.log('\nTraining...');
    nn.train(X, y, 2000, 4, true);
    console.log('\nResults:');
    for (let i = 0; i < X.length; i++) {
        const p = nn.predict(X[i]);
        console.log(`  [${X[i]}] -> ${p[0].toFixed(6)} (expected ${y[i][0]})`);
    }
}

// Parse args
const args = process.argv.slice(2);
if (args.includes('--demo') || args.length === 0) runDemo();
else if (args.includes('--info')) console.log(`mznn v${MZNN_VERSION} — Activations: ${Activations.available().join(', ')} — Optimizers: sgd, adam, adamw`);
else if (args.includes('--version')) console.log(`mznn v${MZNN_VERSION}`);
else runDemo();
