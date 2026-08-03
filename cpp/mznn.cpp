// ============================================================
// mznn.cpp — Mozhi Neural Network (v1.1.0)
// Self-contained binary: embeds Python + JS scripts, runs
// neural network natively in C++, and can emit Python/JS scripts.
//
// Compile: g++ -O2 -s -o mznn mznn.cpp -lm
//
// Modes:
//   ./mznn                        Run XOR demo (C++ native)
//   ./mznn --demo                 Run XOR demo
//   ./mznn --train data.csv       Train on CSV
//   ./mznn --predict model.json i Predict from saved model
//   ./mznn --emit-python         Print embedded Python script
//   ./mznn --emit-js              Print embedded JS script
//   ./mznn --emit-mz              Print embedded .mz wrapper
//   ./mznn --info                 Print library info
//   ./mznn --languages            Show available languages
// ============================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <random>
#include <algorithm>

using namespace std;

// ============================================================
// Embedded Scripts (as C string literals)
// ============================================================

const char* EMBEDDED_PYTHON = R"PYTHON(
import numpy as np
import json, sys, argparse

class Activation:
    @staticmethod
    def sigmoid(x):
        x = np.clip(x, -500, 500)
        return 1.0 / (1.0 + np.exp(-x))
    @staticmethod
    def sigmoid_deriv(x):
        s = Activation.sigmoid(x)
        return s * (1.0 - s)
    @staticmethod
    def tanh(x): return np.tanh(x)
    @staticmethod
    def tanh_deriv(x): return 1.0 - np.tanh(x)**2
    @staticmethod
    def relu(x): return np.maximum(0, x)
    @staticmethod
    def relu_deriv(x): return (x > 0).astype(float)
    @staticmethod
    def softmax(x):
        x = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(x); return e / np.sum(e, axis=-1, keepdims=True)

class NeuralNetwork:
    def __init__(self, layers, activation='sigmoid', loss='mse', lr=0.01):
        self.layers = layers; self.lr = lr
        self.act_name = activation; self.loss_name = loss
        acts = {'sigmoid': (Activation.sigmoid, Activation.sigmoid_deriv),
                'tanh': (Activation.tanh, Activation.tanh_deriv),
                'relu': (Activation.relu, Activation.relu_deriv)}
        self.act, self.act_d = acts.get(activation, acts['sigmoid'])
        self.w = []; self.b = []
        for i in range(len(layers)-1):
            lim = np.sqrt(2.0/layers[i])
            self.w.append(np.random.randn(layers[i], layers[i+1])*lim)
            self.b.append(np.zeros((1, layers[i+1])))
        self.history = []
    def forward(self, X):
        self.zs = []; self.as_ = [X]; a = X
        for i in range(len(self.w)):
            z = np.dot(a, self.w[i]) + self.b[i]
            self.zs.append(z)
            if i == len(self.w)-1 and self.act_name == 'softmax':
                a = Activation.softmax(z)
            else:
                a = self.act(z)
            self.as_.append(a)
        return a
    def backward(self, X, y):
        m = X.shape[0]; out = self.as_[-1]
        if self.act_name == 'softmax':
            d = out - y
        else:
            d = (out - y) * self.act_d(self.zs[-1])
        gws = [None]*len(self.w); gbs = [None]*len(self.b)
        gws[-1] = np.dot(self.as_[-2].T, d)/m
        gbs[-1] = np.sum(d, axis=0, keepdims=True)/m
        for i in range(len(self.w)-2, -1, -1):
            d = np.dot(d, self.w[i+1].T) * self.act_d(self.zs[i])
            gws[i] = np.dot(self.as_[i].T, d)/m
            gbs[i] = np.sum(d, axis=0, keepdims=True)/m
        for i in range(len(self.w)):
            self.w[i] -= self.lr * gws[i]
            self.b[i] -= self.lr * gbs[i]
    def train(self, X, y, epochs=1000, verbose=True):
        X = np.array(X, float); y = np.array(y, float)
        for ep in range(epochs):
            idx = np.random.permutation(X.shape[0])
            for i in range(0, X.shape[0], X.shape[0]):
                self.forward(X[idx]); self.backward(X[idx], y[idx])
            out = self.forward(X)
            loss = np.mean((y - out)**2)
            self.history.append(loss)
            if verbose and (ep % max(1, epochs//10) == 0 or ep == epochs-1):
                acc = np.mean((out >= 0.5).astype(int) == y.astype(int)) if y.shape[1]==1 else np.mean(np.argmax(out,1)==np.argmax(y,1))
                print(f"Epoch {ep}/{epochs} - loss: {loss:.6f} - acc: {acc:.4f}")
    def predict(self, X):
        return self.forward(np.array(X, float))
    def save(self, path):
        json.dump({'layers': self.layers, 'activation': self.act_name,
                   'loss': self.loss_name, 'lr': self.lr,
                   'weights': [w.tolist() for w in self.w],
                   'biases': [b.tolist() for b in self.b]}, open(path,'w'), indent=2)
        print(f"Saved to {path}")
    @staticmethod
    def load(path):
        m = json.load(open(path))
        nn = NeuralNetwork(m['layers'], m['activation'], m['loss'], m['lr'])
        nn.w = [np.array(w) for w in m['weights']]
        nn.b = [np.array(b) for b in m['biases']]
        return nn

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='mznn Python')
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--train')
    parser.add_argument('--predict')
    parser.add_argument('--model')
    parser.add_argument('--layers', type=int, nargs='+', default=[2,4,1])
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.demo:
        X = np.array([[0,0],[0,1],[1,0],[1,1]]); y = np.array([[0],[1],[1],[0]])
        nn = NeuralNetwork([2,4,1], 'tanh', 'mse', 0.5)
        nn.train(X, y, 2000)
        for i in range(4): print(f"  {X[i]} -> {nn.predict([X[i]])[0][0]:.4f} (expected {y[i][0]})")
        print(f"Accuracy: {nn.accuracy(X,y):.4f}" if hasattr(nn,'accuracy') else "")
    elif args.train:
        d = np.loadtxt(args.train, delimiter=',')
        X = d[:,:-1]; y = d[:,-1:].reshape(-1,1)
        nn = NeuralNetwork(args.layers, 'sigmoid', 'mse', 0.1)
        nn.train(X, y, args.epochs)
        if args.output: nn.save(args.output)
    elif args.predict and args.model:
        nn = NeuralNetwork.load(args.model)
        vals = [float(v) for v in args.predict.split(',')]
        pred = nn.predict([vals])
        print(f"Prediction: {pred[0].tolist()}")
)PYTHON";

const char* EMBEDDED_JS = R"JAVASCRIPT(
class NeuralNetwork {
    constructor(layers, activation = 'sigmoid', lr = 0.01) {
        this.layers = layers; this.activation = activation; this.lr = lr;
        this.weights = []; this.biases = [];
        for (let i = 0; i < layers.length - 1; i++) {
            const lim = Math.sqrt(2.0 / layers[i]);
            const w = [], b = [];
            for (let j = 0; j < layers[i]; j++) {
                const row = [];
                for (let k = 0; k < layers[i + 1]; k++) {
                    const u1 = Math.random(), u2 = Math.random();
                    row.push(Math.sqrt(-2*Math.log(u1))*Math.cos(2*Math.PI*u2) * lim);
                } w.push(row);
            } for (let j = 0; j < layers[i+1]; j++) b.push(0);
            this.weights.push(w); this.biases.push(b);
        }
    }
    act(x) { if(this.activation==='sigmoid')return 1/(1+Math.exp(-x)); if(this.activation==='relu')return x>0?x:0; if(this.activation==='tanh')return Math.tanh(x); return 1/(1+Math.exp(-x)); }
    actD(x) { if(this.activation==='sigmoid'){const s=1/(1+Math.exp(-x));return s*(1-s);} if(this.activation==='relu')return x>0?1:0; if(this.activation==='tanh')return 1-Math.tanh(x)**2; const s=1/(1+Math.exp(-x));return s*(1-s); }
    forward(input) { this.zs=[]; this.as_=[input.slice()]; let a=input.slice();
        for(let i=0;i<this.weights.length;i++){const z=[];for(let j=0;j<this.layers[i+1];j++){let s=this.biases[i][j];for(let k=0;k<this.layers[i];k++)s+=a[k]*this.weights[i][k][j];z.push(s);}this.zs.push(z.slice());a=z.map(x=>this.act(x));this.as_.push(a.slice());}return a;}
    backward(input,target){const out=this.forward(input);const n=this.weights.length;const deltas=[];const od=[];for(let j=0;j<out.length;j++)od.push((out[j]-target[j])*this.actD(this.zs[n-1][j]));deltas[n-1]=od;
        for(let i=n-2;i>=0;i--){const d=[];for(let j=0;j<this.layers[i+1];j++){let e=0;for(let k=0;k<this.layers[i+2];k++)e+=deltas[i+1][k]*this.weights[i+1][j][k];d.push(e*this.actD(this.zs[i][j]));}deltas[i]=d;}
        for(let i=0;i<n;i++)for(let j=0;j<this.layers[i+1];j++){for(let k=0;k<this.layers[i];k++)this.weights[i][k][j]-=this.lr*deltas[i][j]*this.as_[i][k];this.biases[i][j]-=this.lr*deltas[i][j];}}
    train(X,y,epochs,verbose=true){for(let ep=0;ep<epochs;ep++){let loss=0,correct=0;const idx=[...Array(X.length).keys()];for(let i=idx.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[idx[i],idx[j]]=[idx[j],idx[i]];}for(const id of idx){this.backward(X[id],y[id]);const p=this.forward(X[id]);for(let j=0;j<p.length;j++)loss+=(p[j]-y[id][j])**2;if(p.length===1){if((p[0]>=0.5?1:0)===(y[id][0]>=0.5?1:0))correct++;}}loss/=X.length;if(verbose&&(ep%Math.max(1,Math.floor(epochs/10))==0||ep==epochs-1))console.log(`Epoch ${ep}/${epochs} - loss: ${loss.toFixed(6)} - acc: ${(correct/X.length).toFixed(4)}`);}}
    predict(input){return this.forward(input);}
}
function runDemo(){console.log('=== mznn: XOR Demo (JavaScript) ===');const X=[[0,0],[0,1],[1,0],[1,1]],y=[[0],[1],[1],[0]];const nn=new NeuralNetwork([2,4,1],'tanh',0.5);console.log(`Layers: [2,4,1] Activation: tanh LR: 0.5`);console.log('Training...');nn.train(X,y,2000,true);console.log('\nResults:');for(let i=0;i<X.length;i++){const p=nn.predict(X[i]);console.log(`  [${X[i]}] -> ${p[0].toFixed(4)} (expected ${y[i][0]})`);}}
runDemo();
)JAVASCRIPT";

// ============================================================
// C++ Neural Network (native execution)
// ============================================================

double sigmoid(double x) {
    if (x < -500) x = -500; if (x > 500) x = 500;
    return 1.0 / (1.0 + exp(-x));
}
double sigmoid_deriv(double x) { double s = sigmoid(x); return s * (1.0 - s); }
double relu(double x) { return x > 0 ? x : 0.0; }
double relu_deriv(double x) { return x > 0 ? 1.0 : 0.0; }

class NeuralNetwork {
public:
    vector<int> layers;
    vector<vector<vector<double>>> weights;
    vector<vector<double>> biases;
    string activation;
    double lr;
    vector<vector<double>> z_vals, a_vals;

    NeuralNetwork(vector<int> lay, string act="sigmoid", double lr=0.01) : layers(lay), activation(act), lr(lr) {
        random_device rd; mt19937 gen(rd()); normal_distribution<double> d(0,1);
        for (size_t i = 0; i < layers.size()-1; i++) {
            double lim = sqrt(2.0/layers[i]);
            auto w = vector<vector<double>>(layers[i], vector<double>(layers[i+1]));
            auto b = vector<double>(layers[i+1], 0.0);
            for (int j = 0; j < layers[i]; j++)
                for (int k = 0; k < layers[i+1]; k++)
                    w[j][k] = d(gen) * lim;
            weights.push_back(w); biases.push_back(b);
        }
    }

    double act(double x) {
        if (activation=="sigmoid") return sigmoid(x);
        if (activation=="relu") return relu(x);
        if (activation=="tanh") return tanh(x);
        return sigmoid(x);
    }
    double actD(double x) {
        if (activation=="sigmoid") return sigmoid_deriv(x);
        if (activation=="relu") return relu_deriv(x);
        if (activation=="tanh") return 1.0 - tanh(x)*tanh(x);
        return sigmoid_deriv(x);
    }

    vector<double> forward(vector<double> input) {
        z_vals.clear(); a_vals.clear(); a_vals.push_back(input);
        auto a = input;
        for (size_t i = 0; i < weights.size(); i++) {
            vector<double> z(layers[i+1], 0.0);
            for (int j = 0; j < layers[i+1]; j++) {
                for (int k = 0; k < layers[i]; k++) z[j] += a[k] * weights[i][k][j];
                z[j] += biases[i][j];
            }
            z_vals.push_back(z);
            a.clear(); a.resize(layers[i+1]);
            for (int j = 0; j < layers[i+1]; j++) a[j] = act(z[j]);
            a_vals.push_back(a);
        }
        return a;
    }

    void backward(vector<double> input, vector<double> target) {
        auto output = forward(input);
        int n = weights.size();
        vector<vector<double>> deltas(n);
        deltas[n-1].resize(layers[n]);
        for (int j = 0; j < layers[n]; j++)
            deltas[n-1][j] = (output[j]-target[j]) * actD(z_vals[n-1][j]);
        for (int i = n-2; i >= 0; i--) {
            deltas[i].resize(layers[i+1]);
            for (int j = 0; j < layers[i+1]; j++) {
                double e = 0;
                for (int k = 0; k < layers[i+2]; k++) e += deltas[i+1][k] * weights[i+1][j][k];
                deltas[i][j] = e * actD(z_vals[i][j]);
            }
        }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < layers[i+1]; j++) {
                for (int k = 0; k < layers[i]; k++) weights[i][k][j] -= lr * deltas[i][j] * a_vals[i][k];
                biases[i][j] -= lr * deltas[i][j];
            }
    }

    void train(vector<vector<double>> X, vector<vector<double>> y, int epochs, bool verbose=true) {
        for (int ep = 0; ep < epochs; ep++) {
            double loss = 0; int correct = 0;
            vector<int> idx(X.size()); for (size_t i=0;i<X.size();i++) idx[i]=i;
            random_device rd; mt19937 g(rd()); shuffle(idx.begin(),idx.end(),g);
            for (int id : idx) {
                backward(X[id], y[id]);
                auto pred = forward(X[id]);
                for (size_t j=0;j<pred.size();j++) loss += (pred[j]-y[id][j])*(pred[j]-y[id][j]);
                if (pred.size()==1) { if ((pred[0]>=0.5?1:0)==(y[id][0]>=0.5?1:0)) correct++; }
            }
            loss /= X.size(); double acc = (double)correct/X.size();
            if (verbose && (ep % max(1,epochs/10)==0 || ep==epochs-1))
                printf("Epoch %d/%d — loss: %.6f — acc: %.4f\n", ep, epochs, loss, acc);
        }
    }

    vector<double> predict(vector<double> input) { return forward(input); }

    void print_summary() {
        printf("Neural Network:\n  Layers: [");
        for (size_t i=0;i<layers.size();i++){printf("%d%s",layers[i],i<layers.size()-1?", ":"");}
        printf("]\n  Activation: %s\n  Learning rate: %.4f\n", activation.c_str(), lr);
    }
};

// ============================================================
// CSV loader
// ============================================================

pair<vector<vector<double>>, vector<vector<double>>> load_csv(const string& path) {
    vector<vector<double>> X, y;
    ifstream f(path); string line;
    while (getline(f, line)) {
        if (line.empty()) continue;
        vector<double> row; stringstream ss(line); string val;
        while (getline(ss, val, ',')) row.push_back(stod(val));
        y.push_back({row.back()}); row.pop_back();
        X.push_back(row);
    }
    return {X, y};
}

// ============================================================
// XOR Demo (native C++)
// ============================================================

void run_demo() {
    printf("=== mznn: XOR Demo (C++ Native) ===\n");
    vector<vector<double>> X = {{0,0},{0,1},{1,0},{1,1}};
    vector<vector<double>> y = {{0},{1},{1},{0}};
    NeuralNetwork nn({2,4,1}, "tanh", 0.5);
    nn.print_summary();
    printf("\nTraining...\n");
    nn.train(X, y, 2000, true);
    printf("\nResults:\n");
    for (size_t i = 0; i < X.size(); i++) {
        auto p = nn.predict(X[i]);
        printf("  [%g, %g] -> %.4f (expected %g)\n", X[i][0], X[i][1], p[0], y[i][0]);
    }
}

// ============================================================
// CLI
// ============================================================

void print_info() {
    printf("============================================\n");
    printf("  mznn — Mozhi Neural Network v1.1.0\n");
    printf("  Binary distribution (no source needed)\n");
    printf("============================================\n\n");
    printf("  Languages: C++ (native), Python (embedded), JS (embedded)\n");
    printf("  Features: MLP, backprop, sigmoid/tanh/relu, save/load\n\n");
    printf("  Usage:\n");
    printf("    ./mznn --demo              XOR demo (C++)\n");
    printf("    ./mznn --train data.csv    Train on CSV\n");
    printf("    ./mznn --emit-python        Print embedded Python script\n");
    printf("    ./mznn --emit-js            Print embedded JS script\n");
    printf("    ./mznn --emit-mz            Print embedded .mz wrapper\n");
    printf("    ./mznn --info               This info\n");
    printf("============================================\n");
}

void emit_python() { printf("%s\n", EMBEDDED_PYTHON); }
void emit_js() { printf("%s\n", EMBEDDED_JS); }
void emit_mz() {
    printf("# mznn wrapper — auto-downloads binary from GitHub\n");
    printf("# Usage: import mod from 'mznn'\n");
    printf("# The binary is downloaded to .mozhi/libs/mznn/mznn\n\n");
    printf("fn _ensure_binary() {\n");
    printf("  if not file_exists('.mozhi/libs/mznn/mznn') {\n");
    printf("    run('mkdir -p .mozhi/libs/mznn')\n");
    printf("    # Download from GitHub release\n");
    printf("    run('curl -fsSL https://github.com/crossberry-in/mznn/releases/download/v1.1.0/mznn-linux-x86_64 -o .mozhi/libs/mznn/mznn')\n");
    printf("    run('chmod +x .mozhi/libs/mznn/mznn')\n");
    printf("  }\n");
    printf("  return '.mozhi/libs/mznn/mznn'\n");
    printf("}\n\n");
    printf("fn demo() { _ensure_binary(); echo(run('.mozhi/libs/mznn/mznn --demo')) }\n");
    printf("fn train(data, layers, epochs, out) { _ensure_binary(); echo(run('.mozhi/libs/mznn/mznn --train ' + data + ' --epochs ' + string(epochs) + (out != '' ? ' --output ' + out : ''))) }\n");
    printf("fn info() { _ensure_binary(); echo(run('.mozhi/libs/mznn/mznn --info')) }\n");
}

int main(int argc, char* argv[]) {
    if (argc < 2) { run_demo(); return 0; }
    string arg = argv[1];
    if (arg == "--demo") run_demo();
    else if (arg == "--info") print_info();
    else if (arg == "--emit-python") emit_python();
    else if (arg == "--emit-js") emit_js();
    else if (arg == "--emit-mz") emit_mz();
    else if (arg == "--languages") {
        printf("C++ (native binary)\nPython (embedded, via --emit-python)\nJavaScript (embedded, via --emit-js)\n");
    }
    else if (arg == "--train" && argc > 2) {
        auto [X, y] = load_csv(argv[2]);
        int epochs = argc > 3 ? atoi(argv[3]) : 1000;
        NeuralNetwork nn({(int)X[0].size(), 4, 1}, "sigmoid", 0.1);
        nn.print_summary();
        printf("Training on %s (%zu samples)...\n", argv[2], X.size());
        nn.train(X, y, epochs, true);
    }
    else { run_demo(); }
    return 0;
}
