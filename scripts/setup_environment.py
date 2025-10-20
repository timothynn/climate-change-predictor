#!/usr/bin/env python3
"""
Environment setup script for climate change predictor
"""

import os
import sys

def create_directory_structure():
    """Create the complete directory structure"""
    directories = [
        'src/data_processing',
        'src/models',
        'src/training',
        'src/evaluation',
        'src/utils',
        'notebooks',
        'data/raw/weather_data',
        'data/raw/soil_data',
        'data/raw/crop_yield_data',
        'data/processed',
        'data/external',
        'config',
        'models/trained_models',
        'models/model_performance',
        'scripts',
        'tests',
        'logs'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")
    
    print("Directory structure created successfully!")

if __name__ == "__main__":
    create_directory_structure()
