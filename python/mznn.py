#!/usr/bin/env python3
"""
Mozhi Neural Network (mznn) — Python Implementation
A lightweight neural network library built from scratch with numpy.

Features:
  - Feedforward neural networks (MLP)
  - Backpropagation with gradient descent
  - Activation functions: sigmoid, tanh, relu, softmax
  - Loss functions: MSE, cross-entropy
  - Save/Load models as JSON
  - Predict, train, evaluate

Usage from Mozhi:
  output = run_py("mznn/python/mznn.py --train data.csv")
  output = run_py("mznn/python/mznn.py --predict model.json input")

Usage from Python:
  from mznn import NeuralNetwork
  nn = NeuralNetwork([2, 4, 1], activation='sigmoid')
  nn.train(X, y, epochs=1000, lr=0.1)
  predictions = nn.predict(X_test)
"""

import numpy as np
import json
import sys
import argparse
import os

# ============================================================
# Activation Functions
# ============================================================

class Activation:
    @staticmethod
    def sigmoid(x):
        x = np.clip(x, -500, 500)
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def sigmoid_derivative(x):
        s = Activation.sigmoid(x)
        return s * (1.0 - s)

    @staticmethod
    def tanh(x):
        return np.tanh(x)

    @staticmethod
    def tanh_derivative(x):
        return 1.0 - np.tanh(x) ** 2

    @staticmethod
    def relu(x):
        return np.maximum(0, x)

    @staticmethod
    def relu_derivative(x):
        return (x > 0).astype(float)

    @staticmethod
    def softmax(x):
        x = x - np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    @staticmethod
    def softmax_derivative(x):
        s = Activation.softmax(x)
        return s * (1.0 - s)

    @staticmethod
    def get(name):
        funcs = {
            'sigmoid': (Activation.sigmoid, Activation.sigmoid_derivative),
            'tanh': (Activation.tanh, Activation.tanh_derivative),
            'relu': (Activation.relu, Activation.relu_derivative),
            'softmax': (Activation.softmax, Activation.softmax_derivative),
        }
        return funcs.get(name, funcs['sigmoid'])


# ============================================================
# Loss Functions
# ============================================================

class Loss:
    @staticmethod
    def mse(y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)

    @staticmethod
    def mse_derivative(y_true, y_pred):
        return 2.0 * (y_pred - y_true) / y_true.shape[0]

    @staticmethod
    def cross_entropy(y_true, y_pred):
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    @staticmethod
    def cross_entropy_derivative(y_true, y_pred):
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return -(y_true / y_pred) + (1 - y_true) / (1 - y_pred)

    @staticmethod
    def get(name):
        funcs = {
            'mse': (Loss.mse, Loss.mse_derivative),
            'cross_entropy': (Loss.cross_entropy, Loss.cross_entropy_derivative),
        }
        return funcs.get(name, funcs['mse'])


# ============================================================
# Neural Network
# ============================================================

class NeuralNetwork:
    """
    Feedforward neural network (Multi-Layer Perceptron).

    Args:
        layers: List of layer sizes, e.g. [2, 4, 1] for 2 inputs, 4 hidden, 1 output
        activation: Activation function name ('sigmoid', 'tanh', 'relu', 'softmax')
        loss: Loss function name ('mse', 'cross_entropy')
        learning_rate: Learning rate for gradient descent
    """

    def __init__(self, layers, activation='sigmoid', loss='mse', learning_rate=0.01):
        self.layers = layers
        self.activation_name = activation
        self.loss_name = loss
        self.learning_rate = learning_rate

        self.act_func, self.act_deriv = Activation.get(activation)
        self.loss_func, self.loss_deriv = Loss.get(loss)

        # Initialize weights and biases
        self.weights = []
        self.biases = []

        for i in range(len(layers) - 1):
            # He/Xavier initialization
            limit = np.sqrt(2.0 / layers[i])
            w = np.random.randn(layers[i], layers[i + 1]) * limit
            b = np.zeros((1, layers[i + 1]))
            self.weights.append(w)
            self.biases.append(b)

        # Training history
        self.history = []

    def forward(self, X):
        """Forward pass through the network."""
        self.z_values = []
        self.a_values = [X]

        a = X
        for i in range(len(self.weights)):
            z = np.dot(a, self.weights[i]) + self.biases[i]
            self.z_values.append(z)

            # Use softmax for output layer if specified, else use main activation
            if i == len(self.weights) - 1 and self.activation_name == 'softmax':
                a = Activation.softmax(z)
            else:
                a = self.act_func(z)
            self.a_values.append(a)

        return a

    def backward(self, X, y):
        """Backward pass (backpropagation)."""
        m = X.shape[0]
        output = self.a_values[-1]

        # Output layer error
        if self.activation_name == 'softmax' and self.loss_name == 'cross_entropy':
            delta = output - y
        else:
            delta = self.loss_deriv(y, output) * self.act_deriv(self.z_values[-1])

        # Backpropagate through layers
        gradients_w = [None] * len(self.weights)
        gradients_b = [None] * len(self.biases)

        gradients_w[-1] = np.dot(self.a_values[-2].T, delta) / m
        gradients_b[-1] = np.sum(delta, axis=0, keepdims=True) / m

        for i in range(len(self.weights) - 2, -1, -1):
            delta = np.dot(delta, self.weights[i + 1].T) * self.act_deriv(self.z_values[i])
            gradients_w[i] = np.dot(self.a_values[i].T, delta) / m
            gradients_b[i] = np.sum(delta, axis=0, keepdims=True) / m

        # Update weights and biases
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * gradients_w[i]
            self.biases[i] -= self.learning_rate * gradients_b[i]

    def train(self, X, y, epochs=1000, batch_size=None, verbose=True):
        """Train the network."""
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)

        if batch_size is None:
            batch_size = X.shape[0]

        for epoch in range(epochs):
            # Mini-batch training
            indices = np.random.permutation(X.shape[0])
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for i in range(0, X.shape[0], batch_size):
                X_batch = X_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]

                self.forward(X_batch)
                self.backward(X_batch, y_batch)

            # Compute loss
            output = self.forward(X)
            loss = self.loss_func(y, output)
            self.history.append(loss)

            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
                acc = self.accuracy(X, y)
                print(f"Epoch {epoch}/{epochs} — loss: {loss:.6f} — acc: {acc:.4f}")

    def predict(self, X):
        """Make predictions."""
        X = np.array(X, dtype=float)
        return self.forward(X)

    def predict_class(self, X, threshold=0.5):
        """Predict binary class (0 or 1)."""
        preds = self.predict(X)
        return (preds >= threshold).astype(int)

    def accuracy(self, X, y):
        """Compute accuracy."""
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)

        if y.shape[1] == 1:
            # Binary classification
            preds = self.predict_class(X)
            return np.mean(preds == y.astype(int))
        else:
            # Multi-class
            preds = np.argmax(self.predict(X), axis=1)
            true = np.argmax(y, axis=1)
            return np.mean(preds == true)

    def save(self, filepath):
        """Save model to JSON file."""
        model = {
            'layers': self.layers,
            'activation': self.activation_name,
            'loss': self.loss_name,
            'learning_rate': self.learning_rate,
            'weights': [w.tolist() for w in self.weights],
            'biases': [b.tolist() for b in self.biases],
            'history': self.history,
        }
        with open(filepath, 'w') as f:
            json.dump(model, f, indent=2)
        print(f"Model saved to {filepath}")

    @staticmethod
    def load(filepath):
        """Load model from JSON file."""
        with open(filepath) as f:
            model = json.load(f)

        nn = NeuralNetwork(
            model['layers'],
            activation=model['activation'],
            loss=model['loss'],
            learning_rate=model['learning_rate']
        )
        nn.weights = [np.array(w) for w in model['weights']]
        nn.biases = [np.array(b) for b in model['biases']]
        nn.history = model.get('history', [])
        return nn

    def summary(self):
        """Print model summary."""
        print(f"Neural Network Architecture:")
        print(f"  Layers: {self.layers}")
        print(f"  Activation: {self.activation_name}")
        print(f"  Loss: {self.loss_name}")
        print(f"  Learning rate: {self.learning_rate}")
        print(f"  Parameters: {sum(w.size + b.size for w, b in zip(self.weights, self.biases))}")
        if self.history:
            print(f"  Final loss: {self.history[-1]:.6f}")


# ============================================================
# CLI Interface (for use from Mozhi via run_py)
# ============================================================

def cli_train(args):
    """Train a model from CSV data."""
    # Load data
    data = np.loadtxt(args.train, delimiter=',')
    X = data[:, :-1]
    y = data[:, -1:].reshape(-1, 1)

    # Create network
    nn = NeuralNetwork(
        layers=args.layers,
        activation=args.activation,
        loss=args.loss,
        learning_rate=args.lr
    )

    print("Training...")
    nn.train(X, y, epochs=args.epochs, verbose=True)

    # Evaluate
    acc = nn.accuracy(X, y)
    print(f"\nFinal accuracy: {acc:.4f}")

    # Save
    if args.output:
        nn.save(args.output)

    return nn


def cli_predict(args):
    """Predict using a saved model."""
    nn = NeuralNetwork.load(args.model)

    # Load input
    if args.input.endswith('.csv'):
        X = np.loadtxt(args.input, delimiter=',')
        if X.ndim == 1:
            X = X.reshape(1, -1)
    else:
        # Parse comma-separated values
        values = [float(v.strip()) for v in args.input.split(',')]
        X = np.array(values).reshape(1, -1)

    predictions = nn.predict(X)
    print("Predictions:")
    for i, pred in enumerate(predictions):
        print(f"  Input {i}: {pred.tolist()}")

    return predictions


def cli_demo():
    """Run XOR demo."""
    print("=== XOR Demo ===")
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])

    nn = NeuralNetwork([2, 4, 1], activation='tanh', loss='mse', learning_rate=0.5)
    nn.train(X, y, epochs=2000, verbose=True)

    print("\nResults:")
    for i in range(len(X)):
        pred = nn.predict(X[i:i+1])[0][0]
        print(f"  {X[i]} → {pred:.4f} (expected {y[i][0]})")

    print(f"\nAccuracy: {nn.accuracy(X, y):.4f}")
    nn.save('/tmp/mznn_xor_model.json')


def main():
    parser = argparse.ArgumentParser(description='Mozhi Neural Network (mznn)')
    parser.add_argument('--train', help='CSV file to train on (last column = target)')
    parser.add_argument('--predict', help='Input to predict (comma-separated or CSV file)')
    parser.add_argument('--model', help='Model JSON file (for predict)')
    parser.add_argument('--output', help='Output model file path')
    parser.add_argument('--layers', type=int, nargs='+', default=[2, 4, 1], help='Layer sizes')
    parser.add_argument('--activation', default='sigmoid', help='Activation: sigmoid/tanh/relu/softmax')
    parser.add_argument('--loss', default='mse', help='Loss: mse/cross_entropy')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=1000, help='Training epochs')
    parser.add_argument('--demo', action='store_true', help='Run XOR demo')

    args = parser.parse_args()

    if args.demo:
        cli_demo()
    elif args.train:
        cli_train(args)
    elif args.predict:
        if not args.model:
            print("Error: --model required for prediction")
            sys.exit(1)
        cli_predict(args)
    else:
        parser.print_help()
        print("\nExamples:")
        print("  python3 mznn.py --demo")
        print("  python3 mznn.py --train data.csv --layers 2 4 1 --epochs 1000 --output model.json")
        print("  python3 mznn.py --predict '0.5,0.3' --model model.json")


if __name__ == '__main__':
    main()
