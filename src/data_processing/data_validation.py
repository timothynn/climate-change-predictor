import pandas as pd
import numpy as np
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)

class DataValidator:
    def __init__(self):
        self.validation_rules = {}
        
    def validate_weather_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate weather data quality"""
        logger.info("Validating weather data...")
        
        # Check required columns
        required_columns = ['date', 'temperature', 'precipitation', 'location']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns in weather data: {missing_columns}")
        
        # Validate data types
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        # Validate value ranges
        if 'temperature' in df.columns:
            # Temperature in Celsius - reasonable range for Earth
            invalid_temp = df[(df['temperature'] < -100) | (df['temperature'] > 60)]
            if len(invalid_temp) > 0:
                logger.warning(f"Found {len(invalid_temp)} records with unrealistic temperatures")
        
        if 'precipitation' in df.columns:
            # Precipitation should be non-negative
            negative_precip = df[df['precipitation'] < 0]
            if len(negative_precip) > 0:
                logger.warning(f"Found {len(negative_precip)} records with negative precipitation")
                df.loc[df['precipitation'] < 0, 'precipitation'] = 0
        
        logger.info("Weather data validation completed")
        return df
    
    def validate_soil_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate soil data quality"""
        logger.info("Validating soil data...")
        
        # Check required columns
        required_columns = ['location', 'soil_type']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns in soil data: {missing_columns}")
        
        # Validate pH range (typically 0-14)
        if 'ph_level' in df.columns:
            invalid_ph = df[(df['ph_level'] < 0) | (df['ph_level'] > 14)]
            if len(invalid_ph) > 0:
                logger.warning(f"Found {len(invalid_ph)} records with invalid pH values")
        
        logger.info("Soil data validation completed")
        return df
    
    def validate_crop_yield_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate crop yield data quality"""
        logger.info("Validating crop yield data...")
        
        required_columns = ['year', 'crop_type', 'yield_kg_hectare', 'location']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns in crop yield data: {missing_columns}")
        
        # Validate yield values (should be positive)
        if 'yield_kg_hectare' in df.columns:
            negative_yield = df[df['yield_kg_hectare'] <= 0]
            if len(negative_yield) > 0:
                logger.warning(f"Found {len(negative_yield)} records with non-positive yield")
        
        logger.info("Crop yield data validation completed")
        return df
    
    def validate_merged_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate merged dataset"""
        logger.info("Validating merged dataset...")
        
        # Check for duplicate records
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            logger.warning(f"Found {duplicates} duplicate records")
            df = df.drop_duplicates()
        
        # Check for missing values
        missing_values = df.isnull().sum()
        if missing_values.sum() > 0:
            logger.warning(f"Missing values found:\n{missing_values[missing_values > 0]}")
        
        logger.info("Merged data validation completed")
        return df
