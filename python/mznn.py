#!/usr/bin/env python3
"""
mznn — Mozhi Neural Network v2.0.0 (Python)

A lightweight, educational neural network library built from scratch with numpy.

Features:
  - Feedforward MLP with configurable architecture
  - Activations: sigmoid, tanh, relu, leaky_relu, elu, gelu, swish, softmax
  - Weight init: xavier, he, orthogonal, normal (auto-selected by activation)
  - Optimizers: sgd, momentum, adam, adamw
  - Loss: mse, cross_entropy (auto-selects output activation)
  - Regularization: L2 weight decay, dropout (with train/eval mode)
  - Mini-batch training with shuffling
  - Save/Load models as versioned JSON (cross-language compatible)
  - Numerical stability: clipped softmax, log-sum-exp, epsilon guards

Usage from Mozhi:
  output = run_py("python/mznn.py --demo")
  output = run_py("python/mznn.py --train data.csv --layers 2 8 1 --epochs 2000")

Usage from Python:
  from mznn import NeuralNetwork
  nn = NeuralNetwork([2, 8, 1], activation='tanh', optimizer='adam', lr=0.01)
  nn.train(X, y, epochs=2000, batch_size=4)
  preds = nn.predict(X_test)

License: MIT
"""

import numpy as np
import json
import sys
import argparse

__version__ = "2.0.0"
MODEL_FORMAT_VERSION = 2  # Bump when serialization format changes


# ============================================================
# Activation Functions (with numerically stable implementations)
# ============================================================

class Activation:
    """Collection of activation functions and their derivatives.

    Each derivative takes the *pre-activation* (z) or the *post-activation* (a)
    depending on what is mathematically convenient; see individual docstrings.
    """

    @staticmethod
    def sigmoid(z):
        """σ(z) = 1 / (1 + e^{-z})  — clipped for stability."""
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def sigmoid_deriv(z):
        """σ'(z) = σ(z) * (1 - σ(z)).  Takes pre-activation z."""
        s = Activation.sigmoid(z)
        return s * (1.0 - s)

    @staticmethod
    def tanh(z):
        """tanh(z)."""
        return np.tanh(z)

    @staticmethod
    def tanh_deriv(z):
        """tanh'(z) = 1 - tanh²(z).  Takes pre-activation z."""
        t = np.tanh(z)
        return 1.0 - t * t

    @staticmethod
    def relu(z):
        """ReLU(z) = max(0, z)."""
        return np.maximum(0, z)

    @staticmethod
    def relu_deriv(z):
        """ReLU'(z) = 1 if z > 0 else 0."""
        return (z > 0).astype(float)

    @staticmethod
    def leaky_relu(z, alpha=0.01):
        """LeakyReLU(z) = z if z > 0 else α*z."""
        return np.where(z > 0, z, alpha * z)

    @staticmethod
    def leaky_relu_deriv(z, alpha=0.01):
        """LeakyReLU'(z) = 1 if z > 0 else α."""
        return np.where(z > 0, 1.0, alpha)

    @staticmethod
    def elu(z, alpha=1.0):
        """ELU(z) = z if z > 0 else α(e^z - 1)."""
        return np.where(z > 0, z, alpha * (np.exp(np.clip(z, -500, 500)) - 1))

    @staticmethod
    def elu_deriv(z, alpha=1.0):
        """ELU'(z) = 1 if z > 0 else ELU(z) + α."""
        return np.where(z > 0, 1.0, Activation.elu(z, alpha) + alpha)

    @staticmethod
    def gelu(z):
        """GELU(z) ≈ 0.5 * z * (1 + tanh(√(2/π) * (z + 0.044715 * z³)))."""
        c = np.sqrt(2.0 / np.pi)
        inner = c * (z + 0.044715 * z ** 3)
        return 0.5 * z * (1.0 + np.tanh(inner))

    @staticmethod
    def gelu_deriv(z):
        """Approximate GELU derivative (tanh approximation)."""
        c = np.sqrt(2.0 / np.pi)
        inner = c * (z + 0.044715 * z ** 3)
        t = np.tanh(inner)
        d_inner = c * (1.0 + 0.134145 * z ** 2)
        return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * d_inner

    @staticmethod
    def swish(z):
        """Swish/SiLU(z) = z * σ(z)."""
        return z * Activation.sigmoid(z)

    @staticmethod
    def swish_deriv(z):
        """Swish'(z) = σ(z) + z * σ(z) * (1 - σ(z))."""
        s = Activation.sigmoid(z)
        return s + z * s * (1.0 - s)

    @staticmethod
    def softmax(z):
        """Numerically stable softmax: subtract max before exp."""
        z_shifted = z - np.max(z, axis=-1, keepdims=True)
        exp_z = np.exp(z_shifted)
        return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

    # --- Registry ---
    _registry = {
        'sigmoid':       (sigmoid,       sigmoid_deriv),
        'tanh':          (tanh,          tanh_deriv),
        'relu':          (relu,          relu_deriv),
        'leaky_relu':    (leaky_relu,    leaky_relu_deriv),
        'elu':           (elu,           elu_deriv),
        'gelu':          (gelu,          gelu_deriv),
        'swish':         (swish,         swish_deriv),
    }

    @staticmethod
    def get(name):
        """Return (forward_fn, deriv_fn) for a named activation."""
        return Activation._registry.get(name, Activation._registry['sigmoid'])

    @staticmethod
    def available():
        """List all available activation function names."""
        return sorted(Activation._registry.keys()) + ['softmax']


# ============================================================
# Weight Initialization
# ============================================================

class Initializer:
    """Weight initialization strategies.

    The choice of initializer can significantly affect convergence speed.
    For ReLU-family activations, He/Kaiming is recommended.
    For sigmoid/tanh, Xavier/Glorot is recommended.
    """

    @staticmethod
    def xavier(fan_in, fan_out, rng=None):
        """Xavier/Glorot normal: std = sqrt(2 / (fan_in + fan_out))."""
        std = np.sqrt(2.0 / (fan_in + fan_out))
        return rng.randn(fan_in, fan_out) * std if rng else np.random.randn(fan_in, fan_out) * std

    @staticmethod
    def he(fan_in, fan_out, rng=None):
        """He/Kaiming normal: std = sqrt(2 / fan_in).  Best for ReLU."""
        std = np.sqrt(2.0 / fan_in)
        return rng.randn(fan_in, fan_out) * std if rng else np.random.randn(fan_in, fan_out) * std

    @staticmethod
    def orthogonal(fan_in, fan_out, rng=None):
        """Orthogonal initialization via QR decomposition."""
        r = rng if rng else np.random
        flat = max(fan_in, fan_out)
        A = r.randn(flat, flat)
        Q, _ = np.linalg.qr(A)
        Q = Q[:fan_in, :fan_out]
        return Q

    @staticmethod
    def normal(fan_in, fan_out, rng=None):
        """Simple normal: std = 0.01."""
        std = 0.01
        return rng.randn(fan_in, fan_out) * std if rng else np.random.randn(fan_in, fan_out) * std

    @staticmethod
    def auto(activation_name, fan_in, fan_out, rng=None):
        """Automatically pick the best initializer for the activation."""
        if activation_name in ('relu', 'leaky_relu', 'elu', 'gelu', 'swish'):
            return Initializer.he(fan_in, fan_out, rng)
        else:
            return Initializer.xavier(fan_in, fan_out, rng)

    @staticmethod
    def get(name):
        """Return initializer function by name."""
        registry = {
            'xavier': Initializer.xavier,
            'he': Initializer.he,
            'orthogonal': Initializer.orthogonal,
            'normal': Initializer.normal,
            'auto': Initializer.auto,
        }
        return registry.get(name, Initializer.xavier)


# ============================================================
# Loss Functions
# ============================================================

class Loss:
    """Loss functions with forward and derivative forms."""

    @staticmethod
    def mse(y_true, y_pred):
        """Mean Squared Error: L = mean((y - ŷ)²)."""
        return np.mean((y_true - y_pred) ** 2)

    @staticmethod
    def mse_deriv(y_true, y_pred):
        """dL/dŷ = 2(ŷ - y) / N."""
        n = max(y_true.shape[0], 1)
        return 2.0 * (y_pred - y_true) / n

    @staticmethod
    def cross_entropy(y_true, y_pred):
        """Binary cross-entropy with epsilon clipping."""
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    @staticmethod
    def cross_entropy_deriv(y_true, y_pred):
        """dL/dŷ = -(y/ŷ - (1-y)/(1-ŷ)) / N."""
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        n = max(y_true.shape[0], 1)
        return (-(y_true / y_pred) + (1 - y_true) / (1 - y_pred)) / n

    @staticmethod
    def categorical_cross_entropy(y_true, y_pred):
        """Categorical cross-entropy for multi-class (with softmax)."""
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1.0)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=-1))

    _registry = {
        'mse': (mse, mse_deriv),
        'cross_entropy': (cross_entropy, cross_entropy_deriv),
        'categorical_cross_entropy': (categorical_cross_entropy, None),  # Special: combined with softmax
    }

    @staticmethod
    def get(name):
        return Loss._registry.get(name, Loss._registry['mse'])


# ============================================================
# Optimizers
# ============================================================

class Optimizer:
    """Base optimizer interface.  Each optimizer holds its own state."""

    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grads):
        """Update params in-place using grads."""
        raise NotImplementedError

    def reset(self):
        """Clear internal state (e.g., momentum buffers)."""
        pass


class SGD(Optimizer):
    """Plain Stochastic Gradient Descent."""

    def step(self, params, grads):
        for i in range(len(params)):
            params[i] -= self.lr * grads[i]


class Momentum(Optimizer):
    """SGD with classical momentum."""

    def __init__(self, lr=0.01, momentum=0.9):
        super().__init__(lr)
        self.momentum = momentum
        self.velocities = None

    def step(self, params, grads):
        if self.velocities is None:
            self.velocities = [np.zeros_like(p) for p in params]
        for i in range(len(params)):
            self.velocities[i] = self.momentum * self.velocities[i] - self.lr * grads[i]
            params[i] += self.velocities[i]

    def reset(self):
        self.velocities = None


class Adam(Optimizer):
    """Adam optimizer (Kingma & Ba, 2014).

    Maintains per-parameter first and second moment estimates.
    """

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None  # First moment
        self.v = None  # Second moment
        self.t = 0     # Timestep

    def step(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        for i in range(len(params)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grads[i]
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grads[i] ** 2)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            params[i] -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)

    def reset(self):
        self.m = None
        self.v = None
        self.t = 0


class AdamW(Optimizer):
    """Adam with decoupled weight decay (Loshchilov & Hutter, 2019)."""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01):
        super().__init__(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.m = None
        self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        for i in range(len(params)):
            # Decoupled weight decay
            params[i] -= self.lr * self.weight_decay * params[i]
            # Adam update
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grads[i]
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grads[i] ** 2)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            params[i] -= self.lr * m_hat / (np.sqrt(v_hat) + self.epsilon)

    def reset(self):
        self.m = None
        self.v = None
        self.t = 0


def create_optimizer(name, lr=0.01, **kwargs):
    """Factory: create an optimizer by name."""
    registry = {
        'sgd': SGD,
        'momentum': Momentum,
        'adam': Adam,
        'adamw': AdamW,
    }
    cls = registry.get(name.lower(), SGD)
    return cls(lr=lr, **kwargs)


# ============================================================
# Neural Network (MLP)
# ============================================================

class NeuralNetwork:
    """
    Multi-Layer Perceptron with modern training features.

    Args:
        layers:          List of layer sizes, e.g. [2, 8, 1]
        activation:      Hidden activation ('sigmoid', 'tanh', 'relu', 'leaky_relu',
                         'elu', 'gelu', 'swish')
        output_activation: Output activation (default: auto from loss)
        loss:            Loss function ('mse', 'cross_entropy', 'categorical_cross_entropy')
        optimizer:       Optimizer name ('sgd', 'momentum', 'adam', 'adamw')
        lr:              Learning rate
        init:            Weight init ('xavier', 'he', 'orthogonal', 'normal', 'auto')
        l2:              L2 weight decay (0 = disabled)
        dropout:         Dropout rate (0 = disabled)
        seed:            Random seed for reproducibility

    Example:
        nn = NeuralNetwork([2, 8, 1], activation='tanh', optimizer='adam',
                           lr=0.005, l2=0.001, dropout=0.1)
        nn.train(X, y, epochs=2000, batch_size=4)
        preds = nn.predict(X_test)
    """

    def __init__(self, layers, activation='sigmoid', output_activation=None,
                 loss='mse', optimizer='sgd', lr=0.01, init='auto',
                 l2=0.0, dropout=0.0, seed=None):
        self.layers = layers
        self.activation_name = activation
        self.loss_name = loss
        self.optimizer_name = optimizer
        self.lr = lr
        self.init_name = init
        self.l2 = l2
        self.dropout_rate = dropout
        self.training = False
        self.history = []

        # Set up RNG
        self.rng = np.random.RandomState(seed) if seed is not None else np.random

        # Auto-select output activation
        if output_activation is None:
            if loss == 'cross_entropy':
                self.output_activation = 'sigmoid'
            elif loss == 'categorical_cross_entropy':
                self.output_activation = 'softmax'
            else:
                self.output_activation = activation
        else:
            self.output_activation = output_activation

        # Get activation functions
        self.act_fn, self.act_deriv = Activation.get(activation)
        if self.output_activation == 'softmax':
            self.out_act_fn = Activation.softmax
            self.out_act_deriv = None  # Handled specially in backward
        else:
            self.out_act_fn, self.out_act_deriv = Activation.get(self.output_activation)

        # Get loss function
        self.loss_fn, self.loss_deriv = Loss.get(loss)

        # Create optimizer
        self.optimizer = create_optimizer(optimizer, lr=lr)

        # Initialize weights and biases
        init_fn = Initializer.get(init)
        self.weights = []
        self.biases = []

        for i in range(len(layers) - 1):
            if init == 'auto':
                w = Initializer.auto(activation, layers[i], layers[i + 1], self.rng)
            else:
                w = init_fn(layers[i], layers[i + 1], self.rng)
            b = np.zeros((1, layers[i + 1]))
            self.weights.append(w)
            self.biases.append(b)

    def _forward(self, X):
        """Forward pass.  Returns output and caches intermediate values."""
        self._z_values = []
        self._a_values = [X]
        self._dropout_masks = []

        a = X
        n_layers = len(self.weights)

        for i in range(n_layers):
            z = np.dot(a, self.weights[i]) + self.biases[i]
            self._z_values.append(z)

            # Apply activation
            if i == n_layers - 1:
                # Output layer
                a = self.out_act_fn(z)
            else:
                a = self.act_fn(z)
                # Apply dropout during training
                if self.training and self.dropout_rate > 0:
                    mask = (self.rng.random_sample(a.shape) > self.dropout_rate).astype(float)
                    a = a * mask / (1.0 - self.dropout_rate)  # Inverted dropout
                    self._dropout_masks.append(mask)

            self._a_values.append(a)

        return a

    def _backward(self, X, y):
        """Backward pass (backpropagation)."""
        m = X.shape[0]
        output = self._a_values[-1]
        n_layers = len(self.weights)

        # Compute output layer delta
        if self.loss_name == 'categorical_cross_entropy' and self.output_activation == 'softmax':
            # Simplified gradient: softmax + CE → (ŷ - y)
            delta = output - y
        elif self.out_act_deriv is not None:
            delta = self.loss_deriv(y, output) * self.out_act_deriv(self._z_values[-1])
        else:
            delta = self.loss_deriv(y, output)

        # Collect gradients
        grad_weights = [None] * n_layers
        grad_biases = [None] * n_layers

        grad_weights[-1] = np.dot(self._a_values[-2].T, delta) / m
        grad_biases[-1] = np.sum(delta, axis=0, keepdims=True) / m

        # Backpropagate through hidden layers
        for i in range(n_layers - 2, -1, -1):
            delta = np.dot(delta, self.weights[i + 1].T)

            # Reverse dropout
            if self.training and self.dropout_rate > 0:
                mask_idx = i
                if mask_idx < len(self._dropout_masks):
                    delta = delta * self._dropout_masks[mask_idx] / (1.0 - self.dropout_rate)

            delta = delta * self.act_deriv(self._z_values[i])
            grad_weights[i] = np.dot(self._a_values[i].T, delta) / m
            grad_biases[i] = np.sum(delta, axis=0, keepdims=True) / m

        # Add L2 regularization to weight gradients
        if self.l2 > 0:
            for i in range(n_layers):
                grad_weights[i] += self.l2 * self.weights[i]

        # Optimizer step
        params = self.weights + self.biases
        grads = grad_weights + grad_biases
        self.optimizer.step(params, grads)

        # Write back
        self.weights = params[:n_layers]
        self.biases = params[n_layers:]

    def train(self, X, y, epochs=1000, batch_size=None, verbose=True,
              validation_data=None):
        """Train the network with mini-batch gradient descent.

        Args:
            X:               Training inputs (N x D)
            y:               Training targets (N x K)
            epochs:          Number of training epochs
            batch_size:      Mini-batch size (None = full batch)
            verbose:         Print progress every 10% of epochs
            validation_data: Optional (X_val, y_val) tuple

        Returns:
            Training history (list of loss values)
        """
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)
        if batch_size is None:
            batch_size = X.shape[0]

        self.history = []

        for epoch in range(epochs):
            self.training = True

            # Shuffle
            indices = self.rng.permutation(X.shape[0])
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            # Mini-batch training
            for i in range(0, X.shape[0], batch_size):
                X_batch = X_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]

                self._forward(X_batch)
                self._backward(X_batch, y_batch)

            # Compute epoch loss
            self.training = False
            output = self._forward(X)
            loss = self.loss_fn(y, output)
            self.history.append(loss)

            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
                msg = f"Epoch {epoch:>5}/{epochs} — loss: {loss:.6f}"
                if validation_data is not None:
                    X_val, y_val = validation_data
                    val_pred = self._forward(np.array(X_val, dtype=float))
                    val_loss = self.loss_fn(np.array(y_val, dtype=float), val_pred)
                    msg += f" — val_loss: {val_loss:.6f}"
                acc = self.accuracy(X, y)
                msg += f" — acc: {acc:.4f}"
                print(msg)

        self.training = False
        return self.history

    def predict(self, X):
        """Make predictions (inference mode — no dropout)."""
        self.training = False
        X = np.array(X, dtype=float)
        return self._forward(X)

    def predict_class(self, X, threshold=0.5):
        """Binary classification: return 0/1 predictions."""
        preds = self.predict(X)
        return (preds >= threshold).astype(int)

    def predict_classes(self, X):
        """Multi-class: return argmax predictions."""
        preds = self.predict(X)
        return np.argmax(preds, axis=1)

    def accuracy(self, X, y):
        """Compute classification accuracy."""
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)

        if y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1):
            # Binary
            preds = self.predict_class(X)
            return np.mean(preds == y.astype(int))
        else:
            # Multi-class
            preds = np.argmax(self.predict(X), axis=1)
            true = np.argmax(y, axis=1)
            return np.mean(preds == true)

    def evaluate(self, X, y):
        """Return dict with loss and accuracy."""
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)
        preds = self.predict(X)
        loss = self.loss_fn(y, preds)
        acc = self.accuracy(X, y)
        return {'loss': float(loss), 'accuracy': float(acc)}

    def save(self, filepath):
        """Save model to JSON file (versioned, cross-language format)."""
        model = {
            'format_version': MODEL_FORMAT_VERSION,
            'library': 'mznn',
            'library_version': __version__,
            'layers': self.layers,
            'activation': self.activation_name,
            'output_activation': self.output_activation,
            'loss': self.loss_name,
            'optimizer': self.optimizer_name,
            'lr': self.lr,
            'init': self.init_name,
            'l2': self.l2,
            'dropout': self.dropout_rate,
            'weights': [w.tolist() for w in self.weights],
            'biases': [b.tolist() for b in self.biases],
            'history': self.history[-100:],  # Keep last 100
        }
        with open(filepath, 'w') as f:
            json.dump(model, f, indent=2)
        print(f"Model saved to {filepath}")
        return filepath

    @staticmethod
    def load(filepath):
        """Load model from JSON file."""
        with open(filepath) as f:
            model = json.load(f)

        nn = NeuralNetwork(
            layers=model['layers'],
            activation=model.get('activation', 'sigmoid'),
            output_activation=model.get('output_activation'),
            loss=model.get('loss', 'mse'),
            optimizer=model.get('optimizer', 'sgd'),
            lr=model.get('lr', 0.01),
            init=model.get('init', 'auto'),
            l2=model.get('l2', 0.0),
            dropout=model.get('dropout', 0.0),
        )
        nn.weights = [np.array(w) for w in model['weights']]
        nn.biases = [np.array(b) for b in model['biases']]
        nn.history = model.get('history', [])
        return nn

    def summary(self):
        """Print a human-readable model summary."""
        n_params = sum(w.size + b.size for w, b in zip(self.weights, self.biases))
        print(f"╔══════════════════════════════════════════╗")
        print(f"║  mznn Neural Network v{__version__:<22s} ║")
        print(f"╠══════════════════════════════════════════╣")
        print(f"║  Layers:          {str(self.layers):<24s} ║")
        print(f"║  Activation:      {self.activation_name:<24s} ║")
        print(f"║  Output act:      {self.output_activation:<24s} ║")
        print(f"║  Loss:            {self.loss_name:<24s} ║")
        print(f"║  Optimizer:       {self.optimizer_name:<24s} ║")
        print(f"║  Learning rate:   {self.lr:<24.4f} ║")
        print(f"║  Init:            {self.init_name:<24s} ║")
        print(f"║  L2 decay:        {self.l2:<24.6f} ║")
        print(f"║  Dropout:         {self.dropout_rate:<24.2f} ║")
        print(f"║  Parameters:      {n_params:<24d} ║")
        if self.history:
            print(f"║  Final loss:      {self.history[-1]:<24.6f} ║")
        print(f"╚══════════════════════════════════════════╝")

    def gradient_check(self, X, y, epsilon=1e-5, tol=1e-4):
        """Numerical gradient check on a small sample.

        Compares analytical gradients to finite differences.
        Returns relative error (should be < 1e-4).
        """
        X = np.array(X[:1], dtype=float)
        y = np.array(y[:1], dtype=float)

        # Analytical gradients
        self.training = False
        self._forward(X)
        self._backward(X, y)

        analytical_grads = []
        for w in self.weights:
            analytical_grads.append(w.copy())  # Gradients were applied; recompute

        # Recompute properly: do forward + backward without optimizer step
        self._forward(X)
        output = self._a_values[-1]
        m = 1

        if self.loss_name == 'categorical_cross_entropy' and self.output_activation == 'softmax':
            delta = output - y
        elif self.out_act_deriv is not None:
            delta = self.loss_deriv(y, output) * self.out_act_deriv(self._z_values[-1])
        else:
            delta = self.loss_deriv(y, output)

        # Numerical gradients for first weight matrix (small check)
        w0 = self.weights[0]
        num_grad = np.zeros_like(w0)
        for i in range(min(w0.size, 10)):  # Check first 10 params
            idx = np.unravel_index(i, w0.shape)
            orig = w0[idx]

            w0[idx] = orig + epsilon
            out_plus = self._forward(X)
            loss_plus = self.loss_fn(y, out_plus)

            w0[idx] = orig - epsilon
            out_minus = self._forward(X)
            loss_minus = self.loss_fn(y, out_minus)

            w0[idx] = orig  # Restore
            num_grad[idx] = (loss_plus - loss_minus) / (2 * epsilon)

        # Compare with analytical
        # Recompute analytical for this layer
        grad_w0 = np.dot(self._a_values[0].T, delta) / m
        if self.l2 > 0:
            grad_w0 += self.l2 * w0

        rel_error = np.max(np.abs(num_grad[:10] - grad_w0[:10])) / \
                    (np.max(np.abs(num_grad[:10])) + np.max(np.abs(grad_w0[:10])) + 1e-8)

        return rel_error


# ============================================================
# CLI Interface
# ============================================================

def cli_demo():
    """Run XOR demo."""
    print("=== mznn XOR Demo (Python) ===\n")

    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])

    nn = NeuralNetwork(
        layers=[2, 8, 1],
        activation='tanh',
        loss='mse',
        optimizer='adam',
        lr=0.01,
        init='auto',
        l2=0.0,
        dropout=0.0,
        seed=42
    )
    nn.summary()
    print("\nTraining...\n")
    nn.train(X, y, epochs=2000, batch_size=4, verbose=True)

    print("\nResults:")
    for i in range(len(X)):
        pred = nn.predict(X[i:i+1])[0][0]
        print(f"  {X[i].tolist()} → {pred:.6f} (expected {y[i][0]})")

    print(f"\nAccuracy: {nn.accuracy(X, y):.4f}")

    # Gradient check
    print("\nGradient check:")
    err = nn.gradient_check(X, y)
    print(f"  Relative error: {err:.2e} ({'PASS' if err < 1e-4 else 'FAIL'})")

    # Save/Load round-trip
    nn.save('/tmp/mznn_xor_v2.json')
    nn2 = NeuralNetwork.load('/tmp/mznn_xor_v2.json')
    assert np.allclose(nn.predict(X), nn2.predict(X), atol=1e-6)
    print(f"  Save/Load round-trip: PASS")


def cli_train(args):
    """Train on CSV data."""
    data = np.loadtxt(args.train, delimiter=',')
    X = data[:, :-1]
    y = data[:, -1:]

    # One-hot encode if multi-class
    if args.loss == 'categorical_cross_entropy':
        n_classes = len(np.unique(data[:, -1]))
        y_onehot = np.zeros((len(y), n_classes))
        for i, c in enumerate(data[:, -1].astype(int)):
            y_onehot[i, c] = 1.0
        y = y_onehot
        if args.layers[-1] != n_classes:
            print(f"Adjusting output layer to {n_classes} classes")
            args.layers[-1] = n_classes

    nn = NeuralNetwork(
        layers=args.layers,
        activation=args.activation,
        loss=args.loss,
        optimizer=args.optimizer,
        lr=args.lr,
        init=args.init,
        l2=args.l2,
        dropout=args.dropout,
        seed=args.seed
    )
    nn.summary()
    print(f"\nTraining on {args.train} ({len(X)} samples)...\n")
    nn.train(X, y, epochs=args.epochs, batch_size=args.batch_size, verbose=True)

    print(f"\nFinal accuracy: {nn.accuracy(X, y):.4f}")

    if args.output:
        nn.save(args.output)


def cli_predict(args):
    """Predict using saved model."""
    nn = NeuralNetwork.load(args.model)

    if args.input.endswith('.csv'):
        X = np.loadtxt(args.input, delimiter=',')
        if X.ndim == 1:
            X = X.reshape(1, -1)
    else:
        values = [float(v.strip()) for v in args.input.split(',')]
        X = np.array(values).reshape(1, -1)

    preds = nn.predict(X)
    print("Predictions:")
    for i, pred in enumerate(preds):
        print(f"  Input {i}: {pred.tolist()}")


def cli_info():
    """Print library info."""
    print(f"mznn v{__version__}")
    print(f"Model format version: {MODEL_FORMAT_VERSION}")
    print(f"\nActivations: {Activation.available()}")
    print(f"Optimizers:  sgd, momentum, adam, adamw")
    print(f"Losses:      mse, cross_entropy, categorical_cross_entropy")
    print(f"Initializers: xavier, he, orthogonal, normal, auto")


def main():
    parser = argparse.ArgumentParser(
        description=f'mznn v{__version__} — Mozhi Neural Network',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 mznn.py --demo
  python3 mznn.py --train data.csv --layers 2 8 1 --optimizer adam --epochs 2000
  python3 mznn.py --predict "0.5,0.3" --model model.json
  python3 mznn.py --info
        """
    )
    parser.add_argument('--demo', action='store_true', help='Run XOR demo')
    parser.add_argument('--train', help='CSV file to train on')
    parser.add_argument('--predict', help='Input to predict (comma-separated)')
    parser.add_argument('--model', help='Model JSON file')
    parser.add_argument('--output', help='Output model file path')
    parser.add_argument('--layers', type=int, nargs='+', default=[2, 8, 1],
                        help='Layer sizes')
    parser.add_argument('--activation', default='tanh',
                        help='Hidden activation: sigmoid/tanh/relu/leaky_relu/elu/gelu/swish')
    parser.add_argument('--loss', default='mse',
                        help='Loss: mse/cross_entropy/categorical_cross_entropy')
    parser.add_argument('--optimizer', default='adam',
                        help='Optimizer: sgd/momentum/adam/adamw')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--init', default='auto',
                        help='Init: xavier/he/orthogonal/normal/auto')
    parser.add_argument('--l2', type=float, default=0.0, help='L2 weight decay')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout rate')
    parser.add_argument('--batch_size', type=int, default=None, help='Mini-batch size')
    parser.add_argument('--epochs', type=int, default=2000, help='Training epochs')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--info', action='store_true', help='Print library info')

    args = parser.parse_args()

    if args.info:
        cli_info()
    elif args.demo:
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


if __name__ == '__main__':
    main()
