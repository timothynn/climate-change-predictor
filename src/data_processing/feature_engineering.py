import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_regression
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)

class FeatureEngineer:
    def __init__(self, config: Dict):
        self.config = config
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        self.feature_selector = None
        
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create temporal features from date column"""
        df = df.copy()
        
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df['year'] = df['date'].dt.year
            df['month'] = df['date'].dt.month
            df['season'] = (df['month'] % 12 + 3) // 3
            df['day_of_year'] = df['date'].dt.dayofyear
            
        return df
    
    def create_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create rolling window features for time series data"""
        df = df.copy()
        numerical_cols = self.config['feature_columns']
        
        for window in self.config['preprocessing']['rolling_windows']:
            for col in numerical_cols:
                if col in df.columns:
                    df[f'{col}_rolling_mean_{window}'] = (
                        df.groupby('location')[col]
                        .rolling(window=window, min_periods=1)
                        .mean()
                        .reset_index(level=0, drop=True)
                    )
                    
        return df
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between important variables"""
        df = df.copy()
        
        # Temperature-precipitation interaction
        if all(col in df.columns for col in ['temperature_avg', 'precipitation']):
            df['temp_precip_interaction'] = df['temperature_avg'] * df['precipitation']
            
        # Soil-moisture interaction
        if all(col in df.columns for col in ['soil_moisture', 'precipitation']):
            df['soil_precip_interaction'] = df['soil_moisture'] * df['precipitation']
            
        return df
    
    def scale_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale numerical features"""
        numerical_cols = [col for col in self.config['feature_columns'] 
                         if col not in self.config['categorical_columns']]
        
        if fit:
            df[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])
        else:
            df[numerical_cols] = self.scaler.transform(df[numerical_cols])
            
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical features"""
        categorical_cols = self.config['categorical_columns']
        
        if fit:
            encoded_array = self.encoder.fit_transform(df[categorical_cols])
        else:
            encoded_array = self.encoder.transform(df[categorical_cols])
            
        encoded_df = pd.DataFrame(
            encoded_array,
            columns=self.encoder.get_feature_names_out(categorical_cols)
        )
        
        # Drop original categorical columns and add encoded ones
        df = df.drop(columns=categorical_cols)
        df = pd.concat([df, encoded_df], axis=1)
        
        return df
    
    def select_features(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Select most important features using statistical tests"""
        if self.config['preprocessing']['feature_selection']:
            n_features = self.config['preprocessing']['n_features']
            self.feature_selector = SelectKBest(score_func=f_regression, k=n_features)
            X_selected = self.feature_selector.fit_transform(X, y)
            
            selected_columns = X.columns[self.feature_selector.get_support()]
            X = pd.DataFrame(X_selected, columns=selected_columns, index=X.index)
            
            logger.info(f"Selected {len(selected_columns)} features")
            
        return X
