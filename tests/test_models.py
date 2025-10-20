import pytest
import numpy as np
import pandas as pd
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models.neural_networks import ClimateNeuralNetwork
from models.traditional_ml import TraditionalMLModels

class TestModels:
    def test_neural_network_initialization(self):
        """Test neural network initialization"""
        config = {
            'models': {
                'neural_network': {
                    'hidden_layers': [64, 32],
                    'activation': 'relu'
                }
            }
        }
        nn = ClimateNeuralNetwork(config)
        assert nn.config == config
    
    def test_traditional_ml_initialization(self):
        """Test traditional ML models initialization"""
        config = {'evaluation': {'random_state': 42}}
        ml_models = TraditionalMLModels(config)
        assert ml_models.config == config

if __name__ == "__main__":
    pytest.main([__file__])
