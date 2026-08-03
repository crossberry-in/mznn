# mznn.py — Mozhi Neural Network Python implementation
# This file is symlinked/copied for package structure
# The actual implementation is in python/mznn.py

# When installed as a Python package:
#   from mznn import NeuralNetwork
#   nn = NeuralNetwork([2, 4, 1], activation='sigmoid')
#   nn.train(X, y, epochs=1000)
#   predictions = nn.predict(X_test)

# This __init__.py makes the module importable
from .mznn import NeuralNetwork, Activation, Loss

__version__ = "1.0.0"
__all__ = ['NeuralNetwork', 'Activation', 'Loss']
