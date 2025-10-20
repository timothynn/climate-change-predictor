import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_processing.data_loader import ClimateDataLoader
from data_processing.feature_engineering import FeatureEngineer

class TestDataProcessing:
    def test_data_loader_initialization(self):
        """Test data loader initialization"""
        config = {'data': {'target_column': 'yield'}}
        loader = ClimateDataLoader(config)
        assert loader.config == config
    
    def test_feature_engineer_initialization(self):
        """Test feature engineer initialization"""
        config = {
            'feature_columns': ['temp', 'precip'],
            'categorical_columns': ['crop_type'],
            'preprocessing': {'feature_selection': True, 'n_features': 10}
        }
        engineer = FeatureEngineer(config)
        assert engineer.config == config

if __name__ == "__main__":
    pytest.main([__file__])
