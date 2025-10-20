#!/usr/bin/env python3
"""
Main script to run the complete climate change impact prediction pipeline
"""

import sys
import os
import argparse
import yaml

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from training.train_pipeline import TrainingPipeline
from utils.config import ConfigLoader
from utils.logger import setup_logger

def main():
    parser = argparse.ArgumentParser(description='Climate Change Impact Prediction Pipeline')
    parser.add_argument('--config', type=str, default='model_config.yaml', 
                       help='Path to configuration file')
    parser.add_argument('--generate-data', action='store_true',
                       help='Generate sample data before running pipeline')
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logger(__name__, args.log_level, 'logs/pipeline.log')
    
    try:
        # Generate sample data if requested
        if args.generate_data:
            logger.info("Generating sample datasets...")
            from scripts.download_datasets import generate_sample_weather_data, generate_sample_soil_data, generate_sample_crop_yield_data
            generate_sample_weather_data()
            generate_sample_soil_data()
            generate_sample_crop_yield_data()
        
        # Load configuration
        config_loader = ConfigLoader()
        model_config = config_loader.load_config('model_config')
        data_config = config_loader.load_config('data_config')
        pipeline_config = config_loader.load_config('pipeline_config')
        
        # Merge configurations
        config = {**model_config, **data_config, **pipeline_config}
        
        # Run training pipeline
        logger.info("Starting climate change impact prediction pipeline...")
        pipeline = TrainingPipeline(config)
        results, best_model = pipeline.run_pipeline()
        
        logger.info(f"Pipeline completed successfully!")
        logger.info(f"Best model: {best_model}")
        logger.info("Results:")
        for model_name, metrics in results.items():
            logger.info(f"  {model_name}: MSE = {metrics['mse']:.4f}, R² = {metrics['r2']:.4f}")
            
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
