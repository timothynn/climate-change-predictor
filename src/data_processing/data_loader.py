import pandas as pd
import numpy as np
import xarray as xr
from typing import Dict, List, Optional
import logging
from .data_validation import DataValidator

logger = logging.getLogger(__name__)

class ClimateDataLoader:
    def __init__(self, config: Dict):
        self.config = config
        self.validator = DataValidator()
        
    def load_weather_data(self, file_path: str) -> pd.DataFrame:
        """Load weather data from various formats"""
        try:
            if file_path.endswith('.nc'):
                # NetCDF format for climate data
                ds = xr.open_dataset(file_path)
                df = ds.to_dataframe().reset_index()
            else:
                # CSV or other formats
                df = pd.read_csv(file_path)
                
            logger.info(f"Weather data loaded: {df.shape}")
            return self.validator.validate_weather_data(df)
            
        except Exception as e:
            logger.error(f"Error loading weather data: {e}")
            raise
    
    def load_soil_data(self, file_path: str) -> pd.DataFrame:
        """Load soil composition and quality data"""
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Soil data loaded: {df.shape}")
            return self.validator.validate_soil_data(df)
            
        except Exception as e:
            logger.error(f"Error loading soil data: {e}")
            raise
    
    def load_crop_yield_data(self, file_path: str) -> pd.DataFrame:
        """Load historical crop yield data"""
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Crop yield data loaded: {df.shape}")
            return self.validator.validate_crop_yield_data(df)
            
        except Exception as e:
            logger.error(f"Error loading crop yield data: {e}")
            raise
    
    def merge_datasets(self, weather_df: pd.DataFrame, soil_df: pd.DataFrame, 
                      yield_df: pd.DataFrame) -> pd.DataFrame:
        """Merge all datasets into a unified DataFrame"""
        try:
            # Merge on common keys (location, date, etc.)
            merged_df = yield_df.merge(
                weather_df, on=['location', 'date'], how='left'
            ).merge(
                soil_df, on=['location'], how='left'
            )
            
            logger.info(f"Merged dataset: {merged_df.shape}")
            return self.validator.validate_merged_data(merged_df)
            
        except Exception as e:
            logger.error(f"Error merging datasets: {e}")
            raise
