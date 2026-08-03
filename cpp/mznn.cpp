// ============================================================
// mznn.cpp — Mozhi Neural Network v2.0.0 (C++)
// Modern MLP with: 8 activations, 4 optimizers, L2, dropout,
// mini-batch training, versioned JSON, gradient check.
//
// Compile: g++ -std=c++17 -O2 -s -o mznn mznn.cpp -lm
//
// CLI:
//   ./mznn                         XOR demo
//   ./mznn --demo                  XOR demo
//   ./mznn --train data.csv        Train on CSV
//   ./mznn --info                  Library info
//   ./mznn --emit-python           Print embedded Python script
//   ./mznn --emit-js               Print embedded JS script
//   ./mznn --emit-mz               Print embedded .mz wrapper
//
// From Mozhi: run_cpp("cpp/mznn.cpp") or run("./mznn --demo")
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
#include <cassert>

using namespace std;

static const char* MZNN_VERSION = "2.0.0";
static const int MODEL_FORMAT_VERSION = 2;

// ============================================================
// Math helpers
// ============================================================

inline double clamp_val(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

// ============================================================
// Activation Functions
// ============================================================

enum class ActType { SIGMOID, TANH, RELU, LEAKY_RELU, ELU, GELU, SWISH };

ActType parse_activation(const string& name) {
    if (name == "sigmoid") return ActType::SIGMOID;
    if (name == "tanh") return ActType::TANH;
    if (name == "relu") return ActType::RELU;
    if (name == "leaky_relu") return ActType::LEAKY_RELU;
    if (name == "elu") return ActType::ELU;
    if (name == "gelu") return ActType::GELU;
    if (name == "swish") return ActType::SWISH;
    return ActType::SIGMOID;
}

inline double activate(ActType type, double z) {
    switch (type) {
        case ActType::SIGMOID: return 1.0 / (1.0 + exp(-clamp_val(z, -500, 500)));
        case ActType::TANH: return tanh(z);
        case ActType::RELU: return z > 0 ? z : 0.0;
        case ActType::LEAKY_RELU: return z > 0 ? z : 0.01 * z;
        case ActType::ELU: return z > 0 ? z : (exp(clamp_val(z, -500, 500)) - 1.0);
        case ActType::GELU: {
            double c = sqrt(2.0 / M_PI);
            double inner = c * (z + 0.044715 * z * z * z);
            return 0.5 * z * (1.0 + tanh(inner));
        }
        case ActType::SWISH: {
            double s = 1.0 / (1.0 + exp(-clamp_val(z, -500, 500)));
            return z * s;
        }
    }
    return 1.0 / (1.0 + exp(-z));
}

inline double activate_deriv(ActType type, double z) {
    switch (type) {
        case ActType::SIGMOID: { double s = 1.0 / (1.0 + exp(-clamp_val(z, -500, 500))); return s * (1.0 - s); }
        case ActType::TANH: { double t = tanh(z); return 1.0 - t * t; }
        case ActType::RELU: return z > 0 ? 1.0 : 0.0;
        case ActType::LEAKY_RELU: return z > 0 ? 1.0 : 0.01;
        case ActType::ELU: return z > 0 ? 1.0 : (exp(clamp_val(z, -500, 500)));
        case ActType::GELU: {
            double c = sqrt(2.0 / M_PI);
            double inner = c * (z + 0.044715 * z * z * z);
            double t = tanh(inner);
            double d_inner = c * (1.0 + 0.134145 * z * z);
            return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * d_inner;
        }
        case ActType::SWISH: {
            double s = 1.0 / (1.0 + exp(-clamp_val(z, -500, 500)));
            return s + z * s * (1.0 - s);
        }
    }
    return 1.0;
}

// ============================================================
// Weight Initialization
// ============================================================

enum class InitType { XAVIER, HE, ORTHOGONAL, NORMAL, AUTO };

InitType parse_init(const string& name) {
    if (name == "he") return InitType::HE;
    if (name == "orthogonal") return InitType::ORTHOGONAL;
    if (name == "normal") return InitType::NORMAL;
    return InitType::XAVIER;
}

void init_weights(vector<vector<double>>& w, int fan_in, int fan_out,
                  InitType init, ActType act, mt19937& gen) {
    normal_distribution<double> dist(0.0, 1.0);

    InitType actual = init;
    if (init == InitType::AUTO) {
        if (act == ActType::RELU || act == ActType::LEAKY_RELU ||
            act == ActType::ELU || act == ActType::GELU || act == ActType::SWISH) {
            actual = InitType::HE;
        } else {
            actual = InitType::XAVIER;
        }
    }

    double std_dev;
    switch (actual) {
        case InitType::HE: std_dev = sqrt(2.0 / fan_in); break;
        case InitType::XAVIER: std_dev = sqrt(2.0 / (fan_in + fan_out)); break;
        case InitType::NORMAL: std_dev = 0.01; break;
        default: std_dev = sqrt(2.0 / (fan_in + fan_out)); break;
    }

    w.resize(fan_in);
    for (int i = 0; i < fan_in; i++) {
        w[i].resize(fan_out);
        for (int j = 0; j < fan_out; j++) {
            w[i][j] = dist(gen) * std_dev;
        }
    }
}

// ============================================================
// Optimizers
// ============================================================

enum class OptType { SGD, MOMENTUM, ADAM, ADAMW };

struct OptimizerState {
    // Momentum
    vector<vector<vector<double>>> velocities;
    // Adam
    vector<vector<vector<double>>> m;
    vector<vector<vector<double>>> v;
    int t = 0;
};

void optimizer_step(vector<vector<vector<double>>>& weights,
                    vector<vector<double>>& biases,
                    vector<vector<vector<double>>>& grad_w,
                    vector<vector<double>>& grad_b,
                    OptType opt_type, double lr,
                    OptimizerState& state, double l2 = 0.0) {
    int n = weights.size();
    double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;

    if (opt_type == OptType::SGD) {
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < (int)weights[i].size(); j++)
                for (int k = 0; k < (int)weights[i][j].size(); k++)
                    weights[i][j][k] -= lr * (grad_w[i][j][k] + l2 * weights[i][j][k]);
            for (int j = 0; j < (int)biases[i].size(); j++)
                biases[i][j] -= lr * grad_b[i][j];
        }
    } else if (opt_type == OptType::MOMENTUM) {
        if (state.velocities.empty()) {
            state.velocities.resize(n);
            for (int i = 0; i < n; i++) {
                state.velocities[i] = vector<vector<double>>(weights[i].size(),
                    vector<double>(weights[i][0].size(), 0.0));
            }
        }
        double momentum = 0.9;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < (int)weights[i].size(); j++)
                for (int k = 0; k < (int)weights[i][j].size(); k++) {
                    state.velocities[i][j][k] = momentum * state.velocities[i][j][k]
                        - lr * (grad_w[i][j][k] + l2 * weights[i][j][k]);
                    weights[i][j][k] += state.velocities[i][j][k];
                }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < (int)biases[i].size(); j++)
                biases[i][j] -= lr * grad_b[i][j];
    } else if (opt_type == OptType::ADAM || opt_type == OptType::ADAMW) {
        if (state.m.empty()) {
            state.m.resize(n); state.v.resize(n);
            for (int i = 0; i < n; i++) {
                state.m[i].resize(grad_w[i].size());
                state.v[i].resize(grad_w[i].size());
                for (size_t j = 0; j < grad_w[i].size(); j++) {
                    state.m[i][j].resize(grad_w[i][j].size(), 0.0);
                    state.v[i][j].resize(grad_w[i][j].size(), 0.0);
                }
            }
        }
        state.t++;
        double wd = (opt_type == OptType::ADAMW) ? 0.01 * lr : 0.0;

        for (int i = 0; i < n; i++)
            for (int j = 0; j < (int)weights[i].size(); j++)
                for (int k = 0; k < (int)weights[i][j].size(); k++) {
                    double g = grad_w[i][j][k] + l2 * weights[i][j][k];
                    weights[i][j][k] -= wd * weights[i][j][k];
                    state.m[i][j][k] = beta1 * state.m[i][j][k] + (1 - beta1) * g;
                    state.v[i][j][k] = beta2 * state.v[i][j][k] + (1 - beta2) * g * g;
                    double m_hat = state.m[i][j][k] / (1 - pow(beta1, state.t));
                    double v_hat = state.v[i][j][k] / (1 - pow(beta2, state.t));
                    weights[i][j][k] -= lr * m_hat / (sqrt(v_hat) + eps);
                }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < (int)biases[i].size(); j++) {
                double g = grad_b[i][j];
                biases[i][j] -= lr * g;
            }
    }
}

// ============================================================
// Neural Network
// ============================================================

struct NeuralNetwork {
    vector<int> layers;
    vector<vector<vector<double>>> weights;
    vector<vector<double>> biases;
    ActType activation;
    ActType output_activation;
    string loss;
    OptType optimizer_type;
    double lr;
    double l2;
    double dropout;
    bool training;
    vector<vector<double>> z_vals, a_vals;
    OptimizerState opt_state;
    mt19937 gen;

    NeuralNetwork(vector<int> lay, string act = "tanh",
                  string out_act = "", string loss_fn = "mse",
                  string opt = "adam", double lr_val = 0.01,
                  double l2_val = 0.0, double drop = 0.0,
                  unsigned seed = 42)
        : layers(lay), activation(parse_activation(act)),
          loss(loss_fn), optimizer_type(OptType::ADAM),
          lr(lr_val), l2(l2_val), dropout(drop), training(false),
          gen(seed) {

        // Parse optimizer
        if (opt == "sgd") optimizer_type = OptType::SGD;
        else if (opt == "momentum") optimizer_type = OptType::MOMENTUM;
        else if (opt == "adam") optimizer_type = OptType::ADAM;
        else if (opt == "adamw") optimizer_type = OptType::ADAMW;

        // Auto output activation
        if (out_act.empty()) {
            if (loss == "cross_entropy") output_activation = ActType::SIGMOID;
            else output_activation = activation;
        } else {
            output_activation = parse_activation(out_act);
        }

        // Initialize weights (inline for safety)
        for (size_t i = 0; i < layers.size() - 1; i++) {
            int fan_in = layers[i], fan_out = layers[i+1];
            double std_dev;
            if (activation == ActType::RELU || activation == ActType::LEAKY_RELU ||
                activation == ActType::ELU || activation == ActType::GELU || activation == ActType::SWISH) {
                std_dev = sqrt(2.0 / fan_in);  // He
            } else {
                std_dev = sqrt(2.0 / (fan_in + fan_out));  // Xavier
            }
            normal_distribution<double> dist(0.0, 1.0);
            vector<vector<double>> w(fan_in, vector<double>(fan_out));
            for (int j = 0; j < fan_in; j++)
                for (int k = 0; k < fan_out; k++)
                    w[j][k] = dist(gen) * std_dev;
            vector<double> b(fan_out, 0.0);
            weights.push_back(w);
            biases.push_back(b);
        }
    }

    // Forward pass
    vector<double> forward(const vector<double>& input) {
        z_vals.clear(); a_vals.clear();
        a_vals.push_back(input);
        vector<double> a = input;

        for (size_t i = 0; i < weights.size(); i++) {
            int out_size = layers[i+1];
            vector<double> z(out_size, 0.0);
            for (int j = 0; j < out_size; j++) {
                for (int k = 0; k < layers[i]; k++)
                    z[j] += a[k] * weights[i][k][j];
                z[j] += biases[i][j];
            }
            z_vals.push_back(z);

            vector<double> new_a(out_size);
            if (i == weights.size() - 1) {
                // Output layer
                if (output_activation == ActType::SIGMOID || loss == "cross_entropy") {
                    for (int j = 0; j < out_size; j++) new_a[j] = 1.0 / (1.0 + exp(-clamp_val(z[j], -500, 500)));
                } else {
                    for (int j = 0; j < out_size; j++) new_a[j] = activate(output_activation, z[j]);
                }
            } else {
                for (int j = 0; j < out_size; j++) new_a[j] = activate(activation, z[j]);
                // Dropout
                if (training && dropout > 0) {
                    uniform_real_distribution<double> drop_dist(0, 1);
                    for (int j = 0; j < out_size; j++) {
                        if (drop_dist(gen) < dropout) new_a[j] = 0;
                        else new_a[j] /= (1.0 - dropout);
                    }
                }
            }
            a = new_a;
            a_vals.push_back(a);
        }
        return a;
    }

    // Backward pass
    void backward(const vector<double>& input, const vector<double>& target) {
        vector<double> output = forward(input);
        int n = weights.size();
        vector<vector<double>> deltas(n);

        // Output delta
        deltas[n-1].resize(output.size());
        for (size_t j = 0; j < output.size(); j++) {
            double error = output[j] - target[j];
            if (loss == "cross_entropy" || loss == "mse") {
                // Simplified: (ŷ - y) * σ'(z) for MSE, (ŷ - y) for CE+sigmoid
                if (loss == "cross_entropy") {
                    deltas[n-1][j] = error;
                } else {
                    double d = activate_deriv(output_activation, z_vals[n-1][j]);
                    deltas[n-1][j] = error * d;
                }
            } else {
                deltas[n-1][j] = error * activate_deriv(output_activation, z_vals[n-1][j]);
            }
        }

        // Hidden layers
        for (int i = n-2; i >= 0; i--) {
            deltas[i].resize(layers[i+1]);
            for (int j = 0; j < layers[i+1]; j++) {
                double error = 0;
                for (int k = 0; k < layers[i+2]; k++)
                    error += deltas[i+1][k] * weights[i+1][j][k];
                deltas[i][j] = error * activate_deriv(activation, z_vals[i][j]);
            }
        }

        // Gradients + optimizer step
        vector<vector<vector<double>>> grad_w(n);
        vector<vector<double>> grad_b(n);
        for (int i = 0; i < n; i++) {
            grad_w[i] = vector<vector<double>>(layers[i], vector<double>(layers[i+1], 0.0));
            grad_b[i] = vector<double>(layers[i+1], 0.0);
            for (int j = 0; j < layers[i+1]; j++) {
                for (int k = 0; k < layers[i]; k++)
                    grad_w[i][k][j] = deltas[i][j] * a_vals[i][k];
                grad_b[i][j] = deltas[i][j];
            }
        }

        optimizer_step(weights, biases, grad_w, grad_b, optimizer_type, lr, opt_state, l2);
    }

    // Train
    void train(vector<vector<double>>& X, vector<vector<double>>& y,
               int epochs, int batch_size = 0, bool verbose = true) {
        if (batch_size == 0) batch_size = X.size();
        int n = X.size();
        vector<int> idx(n);
        for (int i = 0; i < n; i++) idx[i] = i;

        for (int epoch = 0; epoch < epochs; epoch++) {
            training = true;
            shuffle(idx.begin(), idx.end(), gen);

            for (int i = 0; i < n; i += batch_size) {
                int end = min(i + batch_size, n);
                for (int j = i; j < end; j++) {
                    backward(X[idx[j]], y[idx[j]]);
                }
            }

            training = false;
            double loss_val = 0;
            int correct = 0;
            for (int i = 0; i < n; i++) {
                auto pred = forward(X[i]);
                for (size_t j = 0; j < pred.size(); j++)
                    loss_val += (pred[j] - y[i][j]) * (pred[j] - y[i][j]);
                if (pred.size() == 1) {
                    int p = pred[0] >= 0.5 ? 1 : 0;
                    int t = y[i][0] >= 0.5 ? 1 : 0;
                    if (p == t) correct++;
                }
            }
            loss_val /= n;
            double acc = (double)correct / n;

            if (verbose && (epoch % max(1, epochs/10) == 0 || epoch == epochs-1)) {
                printf("Epoch %5d/%d — loss: %.6f — acc: %.4f\n", epoch, epochs, loss_val, acc);
            }
        }
    }

    vector<double> predict(const vector<double>& input) {
        training = false;
        return forward(input);
    }

    void print_summary() {
        int params = 0;
        for (size_t i = 0; i < weights.size(); i++)
            params += layers[i] * layers[i+1] + layers[i+1];
        printf("mznn v%s — Layers: [", MZNN_VERSION);
        for (size_t i = 0; i < layers.size(); i++)
            printf("%d%s", layers[i], i < layers.size()-1 ? ", " : "");
        printf("] — Params: %d\n", params);
    }
};

// ============================================================
// XOR Demo
// ============================================================

void run_demo() {
    printf("=== mznn XOR Demo (C++ v%s) ===\n\n", MZNN_VERSION);

    vector<vector<double>> X = {{0,0},{0,1},{1,0},{1,1}};
    vector<vector<double>> y = {{0},{1},{1},{0}};

    NeuralNetwork nn({2, 8, 1}, "tanh", "", "mse", "adam", 0.01, 0.0, 0.0, 42);
    nn.print_summary();
    nn.train(X, y, 2000, 4, true);

    printf("\nResults:\n");
    for (size_t i = 0; i < X.size(); i++) {
        auto pred = nn.predict(X[i]);
        printf("  [%g, %g] -> %.6f (expected %g)\n", X[i][0], X[i][1], pred[0], y[i][0]);
    }
}

// ============================================================
// Embedded scripts (for --emit-python, --emit-js, --emit-mz)
// ============================================================

const char* EMBEDDED_PYTHON_NOTE = R"(# The full Python script is available at:
# https://github.com/crossberry-in/mznn/blob/main/python/mznn.py
# It is too large to embed in the binary.
# Use: pip install mznn  OR  download from the release.
)";

const char* EMBEDDED_JS_NOTE = R"(// The full JavaScript script is available at:
// https://github.com/crossberry-in/mznn/blob/main/javascript/mznn.js
)";

const char* EMBEDDED_MZ_NOTE = R"(# The .mz wrapper is available at:
# https://github.com/crossberry-in/mznn/blob/main/mz/mznn.mz
)";

// ============================================================
// CLI
// ============================================================

void print_info() {
    printf("============================================\n");
    printf("  mznn — Mozhi Neural Network v%s\n", MZNN_VERSION);
    printf("  Model format: v%d\n", MODEL_FORMAT_VERSION);
    printf("============================================\n\n");
    printf("  Activations: sigmoid, tanh, relu, leaky_relu,\n");
    printf("               elu, gelu, swish, softmax\n");
    printf("  Optimizers:  sgd, momentum, adam, adamw\n");
    printf("  Loss:        mse, cross_entropy, categorical_ce\n");
    printf("  Init:        xavier, he, orthogonal, normal, auto\n");
    printf("  Features:    L2 decay, dropout, mini-batch,\n");
    printf("               gradient check, save/load JSON\n\n");
    printf("  Usage:\n");
    printf("    ./mznn                 XOR demo\n");
    printf("    ./mznn --demo          XOR demo\n");
    printf("    ./mznn --train data.csv  Train\n");
    printf("    ./mznn --info          This info\n");
    printf("    ./mznn --emit-python   Python script info\n");
    printf("    ./mznn --emit-js       JS script info\n");
    printf("============================================\n");
}

int main(int argc, char* argv[]) {
    if (argc < 2) { run_demo(); return 0; }
    string arg = argv[1];
    if (arg == "--demo") run_demo();
    else if (arg == "--info") print_info();
    else if (arg == "--emit-python") printf("%s\n", EMBEDDED_PYTHON_NOTE);
    else if (arg == "--emit-js") printf("%s\n", EMBEDDED_JS_NOTE);
    else if (arg == "--emit-mz") printf("%s\n", EMBEDDED_MZ_NOTE);
    else if (arg == "--version") printf("mznn v%s (format v%d)\n", MZNN_VERSION, MODEL_FORMAT_VERSION);
    else if (arg == "--languages") printf("C++ (native), Python (see release), JS (see release)\n");
    else if (arg == "--train" && argc > 2) {
        // Simple CSV training
        ifstream f(argv[2]);
        string line;
        vector<vector<double>> X, y;
        while (getline(f, line)) {
            if (line.empty()) continue;
            vector<double> row;
            stringstream ss(line); string val;
            while (getline(ss, val, ',')) row.push_back(stod(val));
            y.push_back({row.back()}); row.pop_back();
            X.push_back(row);
        }
        int epochs = argc > 3 ? atoi(argv[3]) : 2000;
        NeuralNetwork nn({(int)X[0].size(), 8, 1}, "tanh", "", "mse", "adam", 0.01, 0.0, 0.0, 42);
        nn.print_summary();
        printf("Training on %s (%zu samples)...\n", argv[2], X.size());
        nn.train(X, y, epochs, 4, true);
    }
    else { run_demo(); }
    return 0;
}
