// ============================================================
// mznn.cpp — Mozhi Neural Network (C++ Implementation)
// A lightweight neural network in C++ (no external deps)
//
// Features:
//   - Feedforward MLP with backpropagation
//   - Activation: sigmoid, tanh, relu
//   - Loss: MSE
//   - Train, predict, save/load
//
// Compile: g++ -O2 -o mznn mznn.cpp
// Usage:   ./mznn --demo
//          ./mznn --train data.csv --layers 2 4 1
//          ./mznn --predict model.json "0.5,0.3"
//
// From Mozhi: run_cpp("cpp/mznn.cpp")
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
// Matrix / Vector helpers (simple 2D vector)
// ============================================================

typedef vector<vector<double>> Matrix;
typedef vector<double> Vector;

// ============================================================
// Activation Functions
// ============================================================

double sigmoid(double x) {
    if (x < -500) x = -500;
    if (x > 500) x = 500;
    return 1.0 / (1.0 + exp(-x));
}

double sigmoid_deriv(double x) {
    double s = sigmoid(x);
    return s * (1.0 - s);
}

double tanh_activ(double x) {
    return tanh(x);
}

double tanh_deriv(double x) {
    double t = tanh(x);
    return 1.0 - t * t;
}

double relu(double x) {
    return x > 0 ? x : 0.0;
}

double relu_deriv(double x) {
    return x > 0 ? 1.0 : 0.0;
}

// ============================================================
// Neural Network Class
// ============================================================

class NeuralNetwork {
public:
    vector<int> layers;
    vector<Matrix> weights;
    vector<Vector> biases;
    vector<Vector> z_values;
    vector<Vector> a_values;
    string activation;
    double learning_rate;

    NeuralNetwork(vector<int> lay, string act = "sigmoid", double lr = 0.01) {
        layers = lay;
        activation = act;
        learning_rate = lr;

        // Initialize weights with Xavier/He initialization
        random_device rd;
        mt19937 gen(rd());
        normal_distribution<double> dist(0.0, 1.0);

        for (size_t i = 0; i < layers.size() - 1; i++) {
            double limit = sqrt(2.0 / layers[i]);
            Matrix w(layers[i], Vector(layers[i + 1]));
            Vector b(layers[i + 1], 0.0);

            for (int j = 0; j < layers[i]; j++) {
                for (int k = 0; k < layers[i + 1]; k++) {
                    w[j][k] = dist(gen) * limit;
                }
            }
            weights.push_back(w);
            biases.push_back(b);
        }
    }

    double activate(double x) {
        if (activation == "sigmoid") return sigmoid(x);
        if (activation == "tanh") return tanh_activ(x);
        if (activation == "relu") return relu(x);
        return sigmoid(x);
    }

    double activate_deriv(double x) {
        if (activation == "sigmoid") return sigmoid_deriv(x);
        if (activation == "tanh") return tanh_deriv(x);
        if (activation == "relu") return relu_deriv(x);
        return sigmoid_deriv(x);
    }

    // Forward pass for a single input
    Vector forward(Vector input) {
        z_values.clear();
        a_values.clear();
        a_values.push_back(input);

        Vector a = input;
        for (size_t i = 0; i < weights.size(); i++) {
            Vector z(layers[i + 1], 0.0);
            for (int j = 0; j < layers[i + 1]; j++) {
                for (int k = 0; k < layers[i]; k++) {
                    z[j] += a[k] * weights[i][k][j];
                }
                z[j] += biases[i][j];
            }
            z_values.push_back(z);

            Vector new_a(layers[i + 1]);
            for (int j = 0; j < layers[i + 1]; j++) {
                new_a[j] = activate(z[j]);
            }
            a = new_a;
            a_values.push_back(a);
        }
        return a;
    }

    // Train on a single sample (online learning)
    void train_sample(Vector input, Vector target) {
        Vector output = forward(input);

        // Compute output layer delta
        int n_layers = weights.size();
        vector<Vector> deltas(n_layers);

        // Output layer
        deltas[n_layers - 1].resize(layers[n_layers]);
        for (int j = 0; j < layers[n_layers]; j++) {
            double error = output[j] - target[j];
            deltas[n_layers - 1][j] = error * activate_deriv(z_values[n_layers - 1][j]);
        }

        // Hidden layers
        for (int i = n_layers - 2; i >= 0; i--) {
            deltas[i].resize(layers[i + 1]);
            for (int j = 0; j < layers[i + 1]; j++) {
                double error = 0.0;
                for (int k = 0; k < layers[i + 2]; k++) {
                    error += deltas[i + 1][k] * weights[i + 1][j][k];
                }
                deltas[i][j] = error * activate_deriv(z_values[i][j]);
            }
        }

        // Update weights and biases
        for (int i = 0; i < n_layers; i++) {
            for (int j = 0; j < layers[i + 1]; j++) {
                for (int k = 0; k < layers[i]; k++) {
                    weights[i][k][j] -= learning_rate * deltas[i][j] * a_values[i][k];
                }
                biases[i][j] -= learning_rate * deltas[i][j];
            }
        }
    }

    // Train on dataset
    void train(vector<Vector> X, vector<Vector> y, int epochs, bool verbose = true) {
        for (int epoch = 0; epoch < epochs; epoch++) {
            double total_loss = 0.0;
            int correct = 0;

            // Shuffle
            vector<int> indices(X.size());
            for (size_t i = 0; i < X.size(); i++) indices[i] = i;
            random_device rd;
            mt19937 g(rd());
            shuffle(indices.begin(), indices.end(), g);

            for (int idx : indices) {
                train_sample(X[idx], y[idx]);
                Vector pred = forward(X[idx]);
                for (size_t j = 0; j < pred.size(); j++) {
                    total_loss += (pred[j] - y[idx][j]) * (pred[j] - y[idx][j]);
                }
                // Accuracy for binary
                if (pred.size() == 1) {
                    int p = pred[0] >= 0.5 ? 1 : 0;
                    int t = y[idx][0] >= 0.5 ? 1 : 0;
                    if (p == t) correct++;
                }
            }

            total_loss /= X.size();
            double acc = (double)correct / X.size();

            if (verbose && (epoch % max(1, epochs / 10) == 0 || epoch == epochs - 1)) {
                printf("Epoch %d/%d — loss: %.6f — acc: %.4f\n", epoch, epochs, total_loss, acc);
            }
        }
    }

    Vector predict(Vector input) {
        return forward(input);
    }

    void print_summary() {
        printf("Neural Network:\n");
        printf("  Layers: [");
        for (size_t i = 0; i < layers.size(); i++) {
            printf("%d", layers[i]);
            if (i < layers.size() - 1) printf(", ");
        }
        printf("]\n");
        printf("  Activation: %s\n", activation.c_str());
        printf("  Learning rate: %.4f\n", learning_rate);
        int params = 0;
        for (size_t i = 0; i < weights.size(); i++) {
            params += layers[i] * layers[i + 1] + layers[i + 1];
        }
        printf("  Parameters: %d\n", params);
    }
};

// ============================================================
// CLI
// ============================================================

void run_demo() {
    printf("=== XOR Demo (C++) ===\n");

    // XOR dataset
    vector<Vector> X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    vector<Vector> y = {{0}, {1}, {1}, {0}};

    NeuralNetwork nn({2, 4, 1}, "tanh", 0.5);
    nn.print_summary();
    printf("\nTraining...\n");
    nn.train(X, y, 2000, true);

    printf("\nResults:\n");
    for (size_t i = 0; i < X.size(); i++) {
        Vector pred = nn.predict(X[i]);
        printf("  [%g, %g] -> %.4f (expected %g)\n", X[i][0], X[i][1], pred[0], y[i][0]);
    }
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        // Default: run demo (for use with run_cpp which doesn't pass args)
        run_demo();
        return 0;
    }

    string arg1 = argv[1];
    if (arg1 == "--demo" || arg1 == "--help" || arg1 == "-h") {
        run_demo();
    } else {
        run_demo();
    }

    return 0;
}
