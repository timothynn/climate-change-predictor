#!/usr/bin/env python3
"""
Script to download sample climate and agricultural datasets
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_sample_weather_data(num_locations: int = 10, num_days: int = 365*5):
    """Generate sample weather data"""
    logger.info("Generating sample weather data...")
    
    locations = [f"Location_{i}" for i in range(num_locations)]
    base_date = datetime(2018, 1, 1)
    
    data = []
    for location in locations:
        for day in range(num_days):
            current_date = base_date + timedelta(days=day)
            
            # Seasonal temperature pattern
            day_of_year = current_date.timetuple().tm_yday
            base_temp = 15 + 10 * np.sin(2 * np.pi * (day_of_year - 81) / 365)
            
            record = {
                'date': current_date.strftime('%Y-%m-%d'),
                'location': location,
                'temperature_avg': base_temp + np.random.normal(0, 3),
                'temperature_min': base_temp - 5 + np.random.normal(0, 2),
                'temperature_max': base_temp + 5 + np.random.normal(0, 2),
                'precipitation': max(0, np.random.exponential(2)),
                'humidity': np.random.uniform(30, 90),
                'wind_speed': np.random.exponential(5),
                'solar_radiation': np.random.uniform(100, 400)
            }
            data.append(record)
    
    df = pd.DataFrame(data)
    
    # Save to file
    os.makedirs('data/raw/weather_data', exist_ok=True)
    df.to_csv('data/raw/weather_data/sample_weather_data.csv', index=False)
    logger.info(f"Weather data saved with {len(df)} records")

def generate_sample_soil_data(num_locations: int = 10):
    """Generate sample soil data"""
    logger.info("Generating sample soil data...")
    
    locations = [f"Location_{i}" for i in range(num_locations)]
    soil_types = ['Loam', 'Clay', 'Sandy', 'Silt', 'Peat']
    
    data = []
    for location in locations:
        record = {
            'location': location,
            'soil_type': np.random.choice(soil_types),
            'ph_level': np.random.uniform(5.0, 8.0),
            'nitrogen_content': np.random.uniform(0.1, 0.5),
            'phosphorus_content': np.random.uniform(0.05, 0.3),
            'potassium_content': np.random.uniform(0.1, 0.4),
            'organic_matter': np.random.uniform(1.0, 5.0),
            'soil_moisture': np.random.uniform(10, 40)
        }
        data.append(record)
    
    df = pd.DataFrame(data)
    
    # Save to file
    os.makedirs('data/raw/soil_data', exist_ok=True)
    df.to_csv('data/raw/soil_data/sample_soil_data.csv', index=False)
    logger.info(f"Soil data saved with {len(df)} records")

def generate_sample_crop_yield_data(num_locations: int = 10, num_years: int = 5):
    """Generate sample crop yield data"""
    logger.info("Generating sample crop yield data...")
    
    locations = [f"Location_{i}" for i in range(num_locations)]
    crop_types = ['Wheat', 'Corn', 'Rice', 'Soybean', 'Barley']
    years = list(range(2018, 2018 + num_years))
    
    data = []
    for location in locations:
        for year in years:
            for crop in crop_types:
                # Base yield with some random variation and slight trend
                base_yield = np.random.normal(3000, 500)
                climate_impact = np.random.normal(0, 200)
                
                record = {
                    'year': year,
                    'location': location,
                    'crop_type': crop,
                    'yield_kg_hectare': max(500, base_yield + climate_impact),
                    'planting_date': f"{year}-03-15",
                    'harvest_date': f"{year}-08-20"
                }
                data.append(record)
    
    df = pd.DataFrame(data)
    
    # Save to file
    os.makedirs('data/raw/crop_yield_data', exist_ok=True)
    df.to_csv('data/raw/crop_yield_data/sample_crop_yield_data.csv', index=False)
    logger.info(f"Crop yield data saved with {len(df)} records")

if __name__ == "__main__":
    logger.info("Starting dataset generation...")
    
    generate_sample_weather_data(num_locations=5, num_days=365*3)
    generate_sample_soil_data(num_locations=5)
    generate_sample_crop_yield_data(num_locations=5, num_years=3)
    
    logger.info("All sample datasets generated successfully!")
